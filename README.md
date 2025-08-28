# Blender Auto Poser

A Blender addon that uses AI to predict poses from sparse inputs.<br>

Based on [ProtoRes: Proto-Residual Network for Pose Authoring via Learned Inverse Kinematics](https://arxiv.org/abs/2106.01981).<br>
Original paper by _Boris N. Oreshkin_, _Florent Bocquelet_, _Félix G. Harvey_, _Bay Raitt_ and _Dominic Laflamme_.<br>

```
@inproceedings{oreshkin2022protores:,
  title={ProtoRes: Proto-Residual Network for Pose Authoring via Learned Inverse Kinematics},
  author={Boris N. Oreshkin and Florent Bocquelet and F{\'{e}}lix G. Harvey and Bay Raitt and Dominic Laflamme},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
```

Iterated with [Pose and Skeleton-aware Neural IK for Pose and Motion Editing](https://studios.disneyresearch.com/2023/12/11/pose-and-skeleton-aware-neural-ik-for-pose-and-motion-editing/).<br>
Original paper by _Dhruv Agrawal_, _Martin Guay_, _Jakob Buhmann_, _Dominik Borer_, and _Robert W. Sumner_.<br>

```
@inproceedings{agrawal2023skel,
  author = {Agrawal, Dhruv and Guay, Martin and Buhmann, Jakob and Borer, Dominik and Sumner, Robert W.},
  title = {Pose and Skeleton-Aware Neural IK for Pose and Motion Editing},
  year = {2023},
  isbn = {9798400703157},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3610548.3618217},
  doi = {10.1145/3610548.3618217},
  booktitle = {SIGGRAPH Asia 2023 Conference Papers},
  articleno = {49},
  numpages = {10},
  location = {Sydney, NSW, Australia},
  series = {SA '23}
}
```

## Download Trained Model

Place the `*.ckpt` file in the `auto_poser/poser/models/` folder.<br>
...................... <- PUT DOWNLOAD LINK HERE

## Training

This is not needed to use the addon, but if you want to train the model yourself, you can follow the instructions below.

### Environment Setup

```bash
# Python version (Blender uses Python 3.11)
Python 3.11.11

# Install dependencies (Virtual Environment is recommended)
# Change the Cuda version to your GPU
pip install -r requirements.txt

# Confirm that torch was installed
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU device name: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'No GPU available')"
```

### Visual Studio Code

I recommend using Visual Studio Code with the extension `Blender Development` by _Jacques Lucke_.<br>
Inside User Settings (JSON) add the following with your specific paths:

```
"blender.additionalArguments": ["E:\\Blender\\projects\\auto_poser.blend"],
"blender.executables": [
  {
    "path": "C:\\Program Files\\Blender Foundation\\Blender 4.4\\blender.exe",
    "name": "",
    "isDebug": false
  }
]
```

And then using command palette (Ctrl+Shift+P) you can run with `Blender: Start` and use `Blender: Reload Addons` to reload the addon if you make any changes.

### Dataset

The dataset I used was created with [mixamo](https://www.mixamo.com/#/) animations. To download animations from it to train, you have to:<br>

- Select the _Y Bot_ character (if you want a different character you have to change constants.py), search for "packs", download them and place the folders inside `auto_poser/data/animations` (create the folders if they don't exist).<br>
- Inside Blender, open the Auto Poser's sidepanel, go to settings and click `Parse Animations`.<br>
- This will take a while, I recommend opening Blender's console to see the progress before starting, or if you are using `Blender Development` by _Jacques Lucke_ you can see the progress in VSCode's terminal.<br>

### Training the Model

```bash
# Start training
python -m poser.trainer

# Or redirect output to log file
python -m poser.trainer > training_output.log 2>&1
```

### Monitoring

```bash
# Launch TensorBoard
tensorboard --logdir=poser\models

# Open TensorBoard in a browser
http://localhost:6006/
http://127.0.0.1:6006/
```
