# WIT-UAS: A Wildland-fire Infrared Thermal Dataset to Detect Crew Assets From Aerial Views

## About

![about](./figures/about.png)

- This dataset contains bounding box annotated Wildland-fire Infrared Thermal (WIT) images for crew assets detection with Unmanned Aerial Systems (UAS). It is captured during prescribed burns. The associated paper can be found [here](https://arxiv.org/pdf/2312.09159.pdf).

- [Available Labels](./dataset.classes)

## Download Dataset

The dataset is public on [Hugging Face](https://huggingface.co/datasets/theairlabcmu/WIT-UAS). You do not need an account or an access key. The script uses only the Python standard library:

```bash
python scripts/download_data.py
unzip WIT-UAV-Dataset_split.zip
```

The training scripts read `WIT-UAV-Dataset_split/` from the root of this repository, so run the commands there.

You can also download the files directly:

- [WIT-UAV-Dataset.zip](https://huggingface.co/datasets/theairlabcmu/WIT-UAS/resolve/main/WIT-UAV-Dataset.zip) (1.8 GB): images and labels, grouped by recording
- [WIT-UAV-Dataset_split.zip](https://huggingface.co/datasets/theairlabcmu/WIT-UAS/resolve/main/WIT-UAV-Dataset_split.zip) (1.8 GB): images and labels, split into train, val, and test

The AirLab server at CMU has a second copy of [WIT-UAV-Dataset.zip](https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/AUTH_ac8533a83cff4d48bc8c608ad222d330/wit-uas-dataset/WIT-UAV-Dataset.zip) and [WIT-UAV-Dataset_split.zip](https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/AUTH_ac8533a83cff4d48bc8c608ad222d330/wit-uas-dataset/WIT-UAV-Dataset_split.zip), but it may not be reachable from outside the CMU network.

## Test Object Detection

Clone the repo locally:

```Shell
git clone --recursive https://github.com/castacks/WIT-UAS-Dataset.git
```

### Environment Setup

There are 2 options:

- Docker (recommended):

  1. Install [**Docker**](https://docs.docker.com/get-docker/) and [**nvidia-docker2**](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#docker)

  1. Run the pre-built docker image (automatically pulls when missing):

     ```Shell
     ./scripts/run.sh
     ```

  1. Attach to the running container:

     ```Shell
     docker attach wit-uas-dataset
     ```

- Conda/Mamba environment manager:

  1. Install [**Anaconda**](https://docs.anaconda.com/anaconda/install/index.html) or [**Mamba**](https://mamba.readthedocs.io/en/latest/installation.html)

  1. Create environment for **WIT**:

     ```Shell
     mamba env create -f environment.yaml
     ```

  1. Activate **WIT**:

     ```Shell
     mamba activate wit-uas
     ```

### Visualization

- Visualization using wandb is optional, but when needed:

  1. Register an account on [wandb.ai](https://wandb.ai/site)

  1. Login to your wandb account locally:

     ```Shell
     wandb login
     ```

Runs are saved to the default account or team of your wandb login, in the project `2023-IROS-WIT-UAV`. To change this, set these environment variables before you start the training:

- `WANDB_ENTITY`: the wandb account or team that receives the runs
- `WANDB_PROJECT`: the project name
- `WANDB_MODE`: `offline` saves the runs only on your computer, and `disabled` turns wandb off. Neither mode needs an account.

For example, to train without wandb:

```Shell
WANDB_MODE=disabled ./model/yolo/train.py
```

### Run training on WIT dataset

To train the models: `./model/yolo/train.py` or `./model/ssd/train.py`

You may need to adjust the batch size according to your GPU memory by using the `--batch-size` argument

## How To Contribute

1. Clone the repo locally

   ```Shell
   git clone --recursive https://github.com/castacks/WIT-UAS-Dataset.git
   ```

1. Create a new branch for your work:

   ```Shell
   git checkout -b <branch-name>
   ```

1. Setup required development environment

   ```Shell
   ./scripts/setup.sh
   ```

## License

The WIT-UAS dataset (the images and labels) is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](./LICENSE-DATASET). You can share and adapt the data for any purpose, including commercial use, if you give appropriate credit. To give credit, cite the paper below.

This license applies only to the dataset. It does not apply to the code in this repository.

## Citation
If you find this repository useful for your work, please cite the following paper:

```bibtex
@INPROCEEDINGS{jong2023wit,
  author={Jong, Andrew and Yu, Mukai and Dhrafani, Devansh and Kailas, Siva and Moon, Brady and Sycara, Katia and Scherer, Sebastian},
  booktitle={2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={WIT-UAS: A Wildland-Fire Infrared Thermal Dataset to Detect Crew Assets from Aerial Views}, 
  year={2023},
  pages={11464-11471},
  url = {https://arxiv.org/pdf/2312.09159},
  doi={10.1109/IROS55552.2023.10341683}
}
```
