# *Self-Supervised Learning and Opportunistic Inference for Continuous Monitoring of Freezing of Gait in Parkinson’s Disease*



***Shovito Barua Soumma, Daniel Peterson, Shyamal Mehta, and Hassan Ghasemzadeh***
---
This paper has been accepted for publication in `ACM Transactions on Computing for Healthcare (ACM Health)` (IF:8).


## Table of Contents

  - [To Cite This Work](#to-cite-this-work)
  - [Abstract](#abstract)
  - [Getting the code](#getting-the-code)
- [Running the code](#running-the-code)
  - [Requirements](#requirements)
  - [Setup Environment](#setup-environment)
  - [Reproducing the Results](#reproducing-the-results)
- [Repository Structure](#repository-structure)
- [Contact](#contact)

## To Cite This Work
```
@article{10.1145/3802589,
author = {Soumma, Shovito Barua and Peterson, Daniel S. and Mehta, Shyamal H. and Ghasemzadeh, Hassan},
title = {Self-Supervised Learning and Opportunistic Inference for Continuous Monitoring of Freezing of Gait in Parkinson’s Disease},
year = {2026},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3802589},
doi = {10.1145/3802589},
note = {Just Accepted},
journal = {ACM Trans. Comput. Healthcare},
month = mar,
keywords = {Parkinson’s Disease, Self Supervised Learning, Wearable Sensors, Freezing of Gait, Movement Disorder, data scarcity, class imbalance, data augmentation, CNN, Freezing of Gait (FoG)}
}
```
## Abstract
Parkinson’s disease (PD) is a progressive neurological disorder that significantly impacts the quality of life, making in-home monitoring of motor symptoms like Freezing of Gait (FoG) critical. However, existing approaches face challenges like uncontrolled environments, reliance on extensive labeled data, and high computational requirements, limiting their real-world deployment. ![](manuscript/method.png) This work presents ***LIFT-PD***, a low-power, self-supervised learning framework for real-time FoG detection using a single accelerometer. Our method combines self-supervised pre-training on unlabeled data with a novel Differential Hopping Windowing Technique to learn from limited labeled instances. An opportunistic Model Activation Module further optimizes power by selectively activating the deep learning model only during active periods. Results show LIFT-PD achieves a 7.25% increase in precision and 4.4% improvement in accuracy over supervised models while using only 40-60% of the labeled training data. Additionally, the Model Activation Module reduces inference time by up to 67% compared to continuous monitoring. LIFT-PD paves the way for practical, energy-efficient, and unobtrusive in-home monitoring of PD patients with minimal labeling requirements.


## Getting the code

You can download a copy of all the files in this repository by cloning the
[git](https://github.com/shovito66/LIFT-PD) repository:
  ```
    git clone git@github.com:shovito66/LIFT-PD.git
  ```
or [download a zip archive](https://github.com/shovito66/LIFT-PD/archive/master.zip).

# Running the code

-----
## Requirements
We use `conda` virtual environments to manage the project dependencies in
isolation.
Thus, you can install our dependencies without causing conflicts with your
setup (even with different Python versions).

Run the following command in the repository folder (where `main.py`
is located) to create a separate environment and install all required
dependencies in it:
    
    conda env create
    

[//]: # (## Reproducing the results)
## Setup Environment
Before running any code you must activate the conda environment:
    
    source activate ENVIRONMENT_NAME

or, if you're on Windows:

    activate ENVIRONMENT_NAME
To install the necessary dependencies, you can use the provided `requirements.txt` file. Run the following command:

    pip install -r requirements.txt

----
## Reproducing the Results
1. **Download the dataset**:
   Download the zip data file and unzip it into a folder named `dataset`. This `dataset` folder should be in the same location as the `main.py` file.

2. **Modify paths if needed**:
   If your data paths differ, you may need to change the following variables in `main.py`:
    ```
   base_path_tdcs = "/path/to/tdcsfog"
   tdcs_meta_path = "/path/to/tdcsfog_metadata.csv"
   root_dir = "/path/to/root_dir"
    ```
3. **Run the code**: 
   ou need to run `main.py` twice with different options:
    - First, set the `option=1` and `fog_analyzer=False` in `variable_initialization()` method, then run the `main.py` file.
    - Then, set the `option=2` and `fog_analyzer=True` in the same method and again run the `main.py` file.
   Run the following command to start the training and testing process:
    ```
    python main.py
    ```

----
# Repository Structure
The repository is structured as follows:

```
LIFT-PD
│   data
│   │   preprocessed_data
│   │   │   ...  
│   │   data_loader.py
│   │   data_visualizer.py
│   │   dhwt.py
│   │   feature_engineering.py
│   │   fog_analyzer.py 
│   │   frame_manager.py
│   │   utilities.py
│   manuscript
│   │   ...
│   model
│   │   model_loader.py
│   │   start_art_models.py
│   │   train_test.py
│   output
│   │   ...
│   LICENSE
│   main.py
│   README.md
│   requirements.txt
```


# Contact
>For any questions or issues, please contact ***[Shovito Barua Soumma](https://www.shovitobarua.com)*** at [shovito@asu.edu](shovito@asu.edu).


[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
