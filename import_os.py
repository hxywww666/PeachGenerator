import os
import math
import glob
import subprocess
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr
from peft import LoraConfig, get_peft_model, PeftModel

# ========== 路径与项目配置 ==========
project_name = "Brad"
dataset_name = "Brad"
root_dir = "./"
main_dir = os.path.join(root_dir, "SD")
project_dir = os.path.join(main_dir, project_name)

images_folder = os.path.join(main_dir, "Datasets", dataset_name)
captions_folder = images_folder
output_folder = os.path.join(project_dir, "logs")
inference_path = os.path.join(project_dir, "inference")
zip_file = os.path.join("./", "sd/数据集.zip")

os.makedirs(images_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)
os.makedirs(inference_path, exist_ok=True)

# ========== 解压数据集 ==========
print("🗂️ 正在检查并解压样例数据集...")

if not os.path.exists(zip_file):
    print("❌ 未找到数据集压缩文件！路径为:", zip_file)
else:
    subprocess.run(f'unzip -q -o -j "{zip_file}" -d "{images_folder}"', shell=True)
    print(f"✅ 项目 {project_name} 已准备好！")

    print("📂 解压后目录内容：")
    for f in sorted(os.listdir(images_folder)):
        print(" -", f)

# ========== 超参数 ==========
resolution = 512
train_batch_size = 2
weight_dtype = torch.bfloat16
snr_gamma = 5
seed = 1126
unet_learning_rate = 1e-4
text_encoder_learning_rate = 1e-4
lr_scheduler_name = "cosine_with_restarts"
lr_warmup_steps = 100
max_train_steps = 2000
num_cycles = 3
pretrained_model_name_or_path = "stablediffusionapi/cyberrealistic-41"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# ========== 数据增强 ==========
train_transform = transforms.Compose([
    transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(resolution),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".PNG", ".JPG", ".JPEG", ".WEBP", ".BMP"]

# ========== 数据集类 ==========
class Text2ImageDataset(torch.utils.data.Dataset):
    def __init__(self, images_folder, captions_folder, transform, tokenizer):
        self.image_paths = sorted([
            p for ext in IMAGE_EXTENSIONS
            for p in glob.glob(os.path.join(images_folder, f"*{ext}"))
        ])
        caption_paths = sorted(glob.glob(os.path.join(captions_folder, "*.txt")))
        captions, valid_image_paths = [], []

        for i, caption_path in enumerate(caption_paths):
            try:
                with open(caption_path, "r", encoding="utf-8") as f:
                    line = f.readline().strip()
                    if line:
                        captions.append(line)
                        if i < len(self.image_paths):
                            valid_image_paths.append(self.image_paths[i])
                    else:
                        print(f"⚠️ 空标注跳过：{caption_path}")
            except Exception as e:
                print(f"❌ 标注读取失败：{caption_path}, 错误: {e}")

        self.image_paths = valid_image_paths
        if len(captions) == 0:
            raise ValueError("❌ 没有有效的文本标注，captions 为空")
        if len(captions) != len(self.image_paths):
            raise ValueError(f"❌ 图片与标注数量不一致：{len(self.image_paths)} vs {len(captions)}")

        print("✅ 数据集加载成功")
        print(f" - 图像数量: {len(self.image_paths)}")
        print(f" - 文本数量: {len(captions)}")
        print(f" - 示例文本: {captions[:3]}")

        inputs = tokenizer(captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt")
        self.input_ids = inputs.input_ids
        self.transform = transform

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        input_id = self.input_ids[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            tensor = self.transform(image)
        except Exception as e:
            print(f"❌ 加载图像失败: {img_path}, 错误: {e}")
            tensor = torch.zeros((3, resolution, resolution))
            input_id = torch.zeros_like(input_id)
        return tensor, input_id

    def __len__(self):
        return len(self.image_paths)

# ========== 模型准备函数 ==========
def prepare_lora_model(lora_config, pretrained_model_name_or_path, model_path=None, resume=False, merge_lora=False):
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model_name_or_path, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model_name_or_path, torch_dtype=weight_dtype, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model_name_or_path, torch_dtype=weight_dtype, subfolder="unet")

    if resume:
        if model_path is None or not os.path.exists(model_path):
            raise ValueError("resume 为 True 时需指定 model_path")
        text_encoder = PeftModel.from_pretrained(text_encoder, os.path.join(model_path, "text_encoder"))
        unet = PeftModel.from_pretrained(unet, os.path.join(model_path, "unet"))
        for p in list(unet.parameters()) + list(text_encoder.parameters()):
            p.requires_grad = True
    else:
        text_encoder = get_peft_model(text_encoder, lora_config)
        unet = get_peft_model(unet, lora_config)

    if merge_lora:
        text_encoder = text_encoder.merge_and_unload()
        unet = unet.merge_and_unload()

    vae.requires_grad_(False)
    unet.to(DEVICE, dtype=weight_dtype)
    vae.to(DEVICE, dtype=weight_dtype)
    text_encoder.to(DEVICE, dtype=weight_dtype)

    return tokenizer, noise_scheduler, unet, vae, text_encoder

# ========== 训练准备 ==========
def prepare_optimizer(unet, text_encoder, unet_lr, text_encoder_lr):
    return torch.optim.AdamW([
        {"params": [p for p in unet.parameters() if p.requires_grad], "lr": unet_lr},
        {"params": [p for p in text_encoder.parameters() if p.requires_grad], "lr": text_encoder_lr}
    ])

def collate_fn(examples):
    pixel_values = torch.stack([e[0] for e in examples])
    input_ids = torch.stack([e[1] for e in examples])
    return {"pixel_values": pixel_values, "input_ids": input_ids}

# ========== 训练流程 ==========
print(f"🚀 当前设备: {DEVICE}")
tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_name_or_path, subfolder="tokenizer")

dataset = Text2ImageDataset(images_folder, captions_folder, train_transform, tokenizer)
train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=train_batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4)

tokenizer, noise_scheduler, unet, vae, text_encoder = prepare_lora_model(
    LoraConfig(r=32, lora_alpha=16, target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "to_k", "to_q", "to_v", "to_out.0"], lora_dropout=0),
    pretrained_model_name_or_path
)

optimizer = prepare_optimizer(unet, text_encoder, unet_learning_rate, text_encoder_learning_rate)

lr_scheduler = get_scheduler(
    lr_scheduler_name, optimizer=optimizer,
    num_warmup_steps=lr_warmup_steps,
    num_training_steps=max_train_steps,
    num_cycles=num_cycles
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

global_step = 0
progress_bar = tqdm(range(max_train_steps), desc="训练步骤")

for epoch in range(math.ceil(max_train_steps / len(train_dataloader))):
    unet.train()
    text_encoder.train()
    for batch in train_dataloader:
        if global_step >= max_train_steps:
            break
        latents = vae.encode(batch["pixel_values"].to(DEVICE, dtype=weight_dtype)).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=DEVICE).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        encoder_hidden_states = text_encoder(batch["input_ids"].to(DEVICE))[0]

        target = noise if noise_scheduler.config.prediction_type == "epsilon" else noise_scheduler.get_velocity(latents, noise, timesteps)
        model_pred = unet(noisy_latents, timesteps, encoder_hidden_states)[0]

        if snr_gamma:
            snr = compute_snr(noise_scheduler, timesteps)
            weights = torch.min(snr, snr_gamma * torch.ones_like(snr)) / (snr if noise_scheduler.config.prediction_type == "epsilon" else (snr + 1))
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none").mean(dim=(1, 2, 3)) * weights
            loss = loss.mean()
        else:
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        progress_bar.update(1)
        global_step += 1

        if global_step % 100 == 0:
            print(f"📌 步骤 {global_step}, 损失: {loss.item()}")

        if global_step % 500 == 0:
            checkpoint_dir = os.path.join(output_folder, f"checkpoint-{global_step}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            unet.save_pretrained(os.path.join(checkpoint_dir, "unet"))
            text_encoder.save_pretrained(os.path.join(checkpoint_dir, "text_encoder"))
            print(f"💾 已保存模型至 {checkpoint_dir}")

# ========== 最终模型保存 ==========
final_path = os.path.join(output_folder, "checkpoint-last")
os.makedirs(final_path, exist_ok=True)
unet.save_pretrained(os.path.join(final_path, "unet"))
text_encoder.save_pretrained(os.path.join(final_path, "text_encoder"))
print(f"✅ 训练完成，模型保存在：{final_path}")
