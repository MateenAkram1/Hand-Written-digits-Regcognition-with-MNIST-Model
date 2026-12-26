# Handwritten digit recognition on MNIST

I trained a small convolutional neural network in PyTorch to classify handwritten digits from 0 to 9. I then used it for two follow-up experiments: comparing variations of the network, and attacking the trained model with adversarial images.

## What is in here

- `MnistModel/`: the base model, with two convolution layers and two fully connected layers, its training script and the trained weights.
- `MNIST CnnModel Comparision/`: the same kind of network in six numbered cases that change where pooling and dropout are applied.
- `FGM Attack on MNIST/`: an attack using the Fast Gradient Sign Method (FGSM), a random-noise version for comparison, and a FastAPI endpoint that runs the FGSM attack on an uploaded image.

## Built with

Python, PyTorch, torchvision, Matplotlib and FastAPI.

## Setup

The repository has no requirements file, so install the packages directly:

```bash
git clone https://github.com/MateenAkram1/Hand-Written-digits-Regcognition-with-MNIST-Model.git
cd Hand-Written-digits-Regcognition-with-MNIST-Model
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision matplotlib pillow fastapi uvicorn python-multipart
```

## Run

The scripts use relative paths, so run each one from its own folder. Each command below starts from the repository root.

```bash
# Train the base model for 10 epochs (overwrites the saved mnist_model.pth)
cd MnistModel && python tain_model.py

# Train one comparison case: asks for a number from 1 to 6, then plots the results
cd "MNIST CnnModel Comparision" && python train_mnist.py

# Compare accuracy on clean, FGSM and noisy images (downloads MNIST, opens plots)
cd "FGM Attack on MNIST" && python testing.py

# Start the attack API
cd "FGM Attack on MNIST" && uvicorn app_fgsm:app
```

With the API running, send it an image and its true label from a second terminal in the same folder:

```bash
curl -X POST -F "image=@test_image.png" -F "epsilon=0.1" "http://localhost:8000/attack?label=3"
```

`success` in the response is true when the model's prediction for the altered image differs from the label you sent.

## Status

This is a learning project, not a packaged tool. Cases 1 and 5 in the comparison are currently the same network, so there are five distinct variations.
