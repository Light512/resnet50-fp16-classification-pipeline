# Image Classification Pipeline with ResNet-50 (FP16 Inference Ready)

This repository provides a modular pipeline for image classification using PyTorch and ResNet-50, including:

- Custom training with learning rate adjustment (LRA)
- Training/validation data split from folders
- Model checkpointing
- Inference with both FP32 and FP16 models
- Docker support for GPU training and deployment

---

---

## Training Instructions

1. **Prepare Data**

   Place your full dataset in a folder named `ABC/` where each subfolder is a class name.

   Then run:

   ```bash
   python utils/train_test_split.py
   ```

   This creates `Data/train/` and `Data/test/` folders.

2. **Start Training**

   ```bash
   python main.py
   ```

   - Automatically saves:
     - `models/best_model.pth`
     - `models/class_names.txt`
     - Intermediate models every 10 epochs

3. **Convert to FP16**

   ```bash
   python model_quantization/convert_to_fp16.py
   ```

   Saves: `models/best_model_fp16.pth`

---

## Inference

### Standard (FP32)

```bash
python Inference/inference.py
```

### FP16 (GPU only)

```bash
python model_quantization/inference_fp16.py
```

- Loads images from `Data/test` organized in subfolders
- Prints predicted class names for each image

---

## Docker Support

###  Build Docker Image

```bash
docker build -t image-classifier .
```

###  Run Training with mtli-gpu (use gpu 1 and 2 if their are more than 1 gpu but only need to run on specified gpu's)

```bash
docker run \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES=1,2 \
  --shm-size=8g \
  -v $(pwd):/app \
  -it --rm \
  --name image-trainer \
  image-classifier
```
