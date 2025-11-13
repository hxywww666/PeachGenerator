# PeachGenerator

An image generation project based on Stable Diffusion, supporting LoRA model training and Web API image generation services.

## Project Overview

PeachGenerator is a complete image generation solution that includes:
- **LoRA Model Training**: Train Stable Diffusion LoRA models using custom datasets
- **Image Generation API**: Flask-based Web API service that supports generating high-quality images through text prompts

## Features

### Training Features (`import_os.py`)
- Support for custom dataset training of LoRA models
- Uses PEFT (Parameter-Efficient Fine-Tuning) technology for efficient training
- Automatic dataset extraction and preprocessing
- Support for resuming training from checkpoints
- Automatic training checkpoint saving

### Image Generation API (`fig.py`)
- Flask-based RESTful API
- CORS cross-origin request support
- Integrated image post-processing (denoising, sharpening, contrast enhancement)
- Automatic memory management, optimized GPU memory usage

## Requirements

- Python 3.8+
- CUDA-supported GPU (recommended)
- At least 8GB VRAM (16GB+ recommended)

## Installation

```bash
pip install torch torchvision
pip install diffusers transformers
pip install peft accelerate
pip install flask flask-cors
pip install pillow opencv-python numpy
pip install tqdm
```

## Project Structure

```
PeachGenerator/
├── fig.py              # Flask API service (image generation)
├── import_os.py        # LoRA model training script
└── README.md           # Project documentation
```

## Usage

### 1. Training LoRA Models

1. Prepare the dataset:
   - Place image files in the `./SD/Datasets/Brad/` directory
   - Create corresponding `.txt` annotation files for each image (filenames must match)

2. Configure training parameters:
   Modify the following parameters in `import_os.py`:
   ```python
   project_name = "Brad"              # Project name
   resolution = 512                    # Image resolution
   train_batch_size = 2               # Batch size
   max_train_steps = 2000             # Training steps
   unet_learning_rate = 1e-4          # UNet learning rate
   text_encoder_learning_rate = 1e-4  # Text encoder learning rate
   ```

3. Run training:
   ```bash
   python import_os.py
   ```

4. After training completes, the model will be saved in `./SD/Brad/logs/checkpoint-last/`

### 2. Starting the Image Generation API

1. Ensure the LoRA model has been trained (or use a pre-trained model)

2. Check configuration:
   Verify the following paths in `fig.py`:
   ```python
   pretrained_model = "stablediffusionapi/cyberrealistic-41"
   lora_weights_path = "./SD/Brad/logs/checkpoint-last"
   ```

3. Start the service:
   ```bash
   python fig.py
   ```

4. The API will start at `http://localhost:5000`

### 3. Using the API to Generate Images

Send a POST request to the `/generate` endpoint:

```bash
curl -X POST http://localhost:5000/generate \
  -F "prompt=a beautiful landscape painting, high resolution, rich details"
```

Or using Python:

```python
import requests

response = requests.post(
    'http://localhost:5000/generate',
    data={'prompt': 'a beautiful landscape painting, high resolution, rich details'}
)

if response.status_code == 200:
    with open('generated_image.png', 'wb') as f:
        f.write(response.content)
    print("Image saved as generated_image.png")
```

## Configuration

### Training Parameters

- `resolution`: Training image resolution (default: 512)
- `train_batch_size`: Batch size (adjust according to VRAM)
- `max_train_steps`: Maximum training steps
- `unet_learning_rate`: UNet learning rate
- `text_encoder_learning_rate`: Text encoder learning rate
- `lr_scheduler_name`: Learning rate scheduler (default: "cosine_with_restarts")

### LoRA Configuration

- `r`: LoRA rank (default: 32)
- `lora_alpha`: LoRA alpha parameter (default: 16)
- `target_modules`: Target module list

### Generation Parameters

- `num_inference_steps`: Inference steps (default: 30)
- `guidance_scale`: Guidance scale (default: 7.5)

## Image Post-Processing

Generated images are automatically processed with the following steps:
1. **Denoising**: Remove noise using median filtering
2. **Sharpening**: Apply sharpening filter to enhance details
3. **Contrast Enhancement**: Increase image contrast (1.5x)

## Notes

1. **Memory Management**: The project implements automatic memory cleanup, but it's recommended to wait for memory release after generating images
2. **Model Path**: Ensure the LoRA weights path is correct, otherwise the base model will be used
3. **Dataset Format**: Training datasets require images and corresponding text annotation files
4. **CORS Configuration**: Currently allows cross-origin requests from all sources; restrict as needed for production environments

## Troubleshooting

### Insufficient VRAM
- Reduce `train_batch_size`
- Use `torch.float16` or `torch.bfloat16`
- Reduce `resolution`

### Model Loading Failure
- Check if the model path is correct
- Verify all dependencies are installed
- Check network connection (models need to be downloaded on first run)

### Training Interruption
- Use `resume=True` parameter to resume training from checkpoint
- Checkpoints are saved in `./SD/Brad/logs/checkpoint-{step}/`

## License

This project is for learning and research purposes only.

## Contributing

Issues and Pull Requests are welcome!

## Changelog

- Initial version: Support for LoRA training and Flask API image generation
