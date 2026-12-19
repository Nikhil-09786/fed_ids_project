# Data

The dataset is not stored in this repository.

1. Download the TON_IoT **network** train/test file from the official UNSW page:
   https://research.unsw.edu.au/projects/toniot-datasets
   (folder `Train_Test_datasets/Train_Test_Network_dataset/`).
2. Save it here as `data/train_test_network.csv` (or pass `--data PATH`).

The internship used a 211,043-row version (161,043 attack / 50,000 normal, 10 classes in `type`).
The pipeline works with any version that has the standard Zeek columns plus `label` and `type`.

For tests without the real file: `python -m fedids.synthetic data/synthetic_ton_iot.csv 3000`
(synthetic data only exercises the code; its scores mean nothing).

If you use TON_IoT, cite the dataset papers listed on the UNSW page.
