import numpy as np
import pytest

from fedids import federated, models, synthetic
from fedids.config import Config, LEAKAGE_COLUMNS
from fedids.data import prepare
from fedids.metrics import evaluate


@pytest.fixture(scope="module")
def raw():
    return synthetic.make(1500, seed=1)


def _cfg(**kw):
    c = Config(seeds=[0], epochs=1, rounds=2, local_epochs=1, num_clients=3, batch_size=64, quick=True)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_clean_protocol_drops_leakage_and_duplicates(raw):
    d = prepare(_cfg(protocol="clean"), 0, df=raw)
    assert not set(LEAKAGE_COLUMNS) & set(d.feature_names)
    assert d.stats["duplicates_removed"] > 0
    assert len(d.y_train) + len(d.y_val) + len(d.y_test) == d.stats["rows_after_cleaning"]
    # scaler fit on train only -> train columns ~ zero mean, test not forced to be
    assert np.allclose(d.X_train.mean(0), 0, atol=1e-4)


def test_v1_protocol_reproduces_original_pipeline(raw):
    d = prepare(_cfg(protocol="v1"), 0, df=raw)
    assert {"src_port", "dst_port", "ts"} <= set(d.feature_names)
    assert d.stats["duplicates_removed"] == 0


def test_v1_model_matches_report_parameter_count():
    assert models.build("cnn_attention", 32, 2).count_params() == 100_353


def test_lightweight_models_are_small():
    assert models.build("ft_attention", 20, 2).count_params() < 5_000
    assert models.build("mlp", 20, 2).count_params() < 5_000


@pytest.mark.parametrize("part", ["iid", "dirichlet", "ip"])
def test_partitions_cover_training_set_exactly_once(raw, part):
    cfg = _cfg(partition=part, dirichlet_alpha=0.5)
    d = prepare(cfg, 0, df=raw)
    shards = federated.partition(cfg, d, 0)
    allidx = np.concatenate(shards)
    assert len(allidx) == len(d.y_train) == len(np.unique(allidx))


def test_ip_partition_keeps_each_ip_on_one_client(raw):
    cfg = _cfg(partition="ip")
    d = prepare(cfg, 0, df=raw)
    shards = federated.partition(cfg, d, 0)
    owner = {}
    for c, s in enumerate(shards):
        for ip in d.meta_train["dst_ip"].iloc[s].unique():
            assert owner.setdefault(ip, c) == c


def test_fedavg_is_sample_weighted():
    a, b = [np.zeros(3)], [np.ones(3)]
    out = federated.fedavg([(a, 1), (b, 3)])
    assert np.allclose(out[0], 0.75)


def test_metrics_binary_and_multiclass():
    y = np.array([0, 0, 1, 1])
    m = evaluate(y, np.array([0.1, 0.6, 0.8, 0.9]), ["normal", "attack"])
    assert m["accuracy"] == 0.75 and m["false_alarm_rate"] == 0.5
    p = np.eye(3)[[0, 1, 2, 2]]
    m = evaluate(np.array([0, 1, 2, 1]), p, ["a", "b", "c"])
    assert m["accuracy"] == 0.75 and "per_class_f1" in m


@pytest.mark.parametrize("strategy", ["fedavg", "fedprox", "fedavgm"])
def test_native_federated_end_to_end(raw, strategy):
    cfg = _cfg(fl_engine="native", strategy=strategy, partition="iid")
    d = prepare(cfg, 0, df=raw)
    model, res = federated.train(cfg, d, 0, "mlp")
    assert res["best_round"] >= 1 and 0 <= res["test"]["accuracy"] <= 1
    assert len(res["history"]) == cfg.rounds + 1


def test_local_trainer_keeps_learning_rate_and_learns(raw):
    import keras
    cfg = _cfg(local_epochs=3)
    d = prepare(cfg, 0, df=raw)
    m = models.build("mlp", d.X_train.shape[1], 2)
    w0 = m.get_weights()
    loss0 = m.evaluate(d.X_train, d.y_train, verbose=0)[0]
    federated.local_train(m, w0, d.X_train, d.y_train, cfg, 0.0, 0)
    federated.local_train(m, m.get_weights(), d.X_train, d.y_train, cfg, 0.0, 1)  # second call = after reset
    lr = [v for v in federated._TRAINERS[id(m)].opt.variables if "learning_rate" in v.name][0]
    assert abs(float(lr.numpy()) - cfg.learning_rate) < 1e-7
    assert m.evaluate(d.X_train, d.y_train, verbose=0)[0] < loss0 * 0.9


def test_server_optimizer_fedavg_is_plain_average():
    from fedids.config import Config
    from fedids import federated as F
    w = [np.ones(3)]
    opt = F.ServerOptimizer(Config(strategy="fedavg"), w)
    assert np.allclose(opt.step(w, [np.zeros(3)])[0], 0.0)  # fedavg ignores momentum/v, returns avg


@pytest.mark.parametrize("strategy", ["fedadam", "fedyogi", "fedadagrad"])
def test_adaptive_server_optimizer_descends_pseudogradient(strategy):
    from fedids.config import Config
    from fedids import federated as F
    cfg = Config(strategy=strategy, server_lr=0.1)
    w = [np.ones(4)]
    opt = F.ServerOptimizer(cfg, [x.copy() for x in w])
    avg = [np.zeros(4)]           # clients pull weights toward 0 -> global should move toward 0
    for _ in range(3):
        w = opt.step(w, avg)
    assert (w[0] < 1.0).all() and np.isfinite(w[0]).all()
