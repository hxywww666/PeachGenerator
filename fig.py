# import torch
# from diffusers import StableDiffusionPipeline, UNet2DConditionModel
# from transformers import CLIPTextModel, CLIPTokenizer
# from peft import PeftModel
# from PIL import Image, ImageEnhance
# import cv2
# import numpy as np
# import gc  # 🔁 回收内存用

# # ==== 配置路径 ====
# pretrained_model = "stablediffusionapi/cyberrealistic-41"
# lora_weights_path = "./SD/Brad/logs/checkpoint-last"

# # ==== 用户输入 ====
# prompt = input("请输入你想生成的图像描述：\n👉 ")

# # ==== 清理显存（加载前） ====
# torch.cuda.empty_cache()

# # ==== 加载 Tokenizer ====
# tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")

# # ==== 加载 base 模型组件 ====
# text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
# unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")

# # ==== 加载 LoRA 权重 ====
# text_encoder = PeftModel.from_pretrained(text_encoder, f"{lora_weights_path}/text_encoder").merge_and_unload()
# unet = PeftModel.from_pretrained(unet, f"{lora_weights_path}/unet").merge_and_unload()

# # ==== 构建 Pipeline ====
# pipe = StableDiffusionPipeline.from_pretrained(
#     pretrained_model,
#     text_encoder=text_encoder,
#     unet=unet,
#     torch_dtype=torch.float16,
#     safety_checker=None,
# ).to("cuda")

# # ==== 推理并保存 ====
# output_path = "result.png"

# with torch.autocast("cuda"):
#     image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]

# # ==== 清晰化处理 ====
# # 转换为 OpenCV 图像格式进行处理
# image_cv = np.array(image)
# image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)

# # --- 步骤 1: 去噪声 (中值滤波) ---
# denoised_image = cv2.medianBlur(image_cv, 3)

# # --- 步骤 2: 锐化 ---
# sharpen_kernel = np.array([[-1, -1, -1],
#                            [-1,  9, -1],
#                            [-1, -1, -1]])

# sharpened_image = cv2.filter2D(denoised_image, -1, sharpen_kernel)

# # 转换为 PIL 格式进行保存
# sharpened_image_pil = Image.fromarray(cv2.cvtColor(sharpened_image, cv2.COLOR_BGR2RGB))

# # --- 步骤 3: 调整对比度 (可选) ---
# enhancer = ImageEnhance.Contrast(sharpened_image_pil)
# sharpened_image_pil = enhancer.enhance(1.5)  # 增加对比度

# # 保存处理后的图像
# sharpened_image_pil.save(output_path)
# print(f"\n✅ 已生成图像并保存在：{output_path}")

# # ==== 清理变量 + 回收内存 ====
# del image, sharpened_image_pil
# gc.collect()
# torch.cuda.empty_cache()  # ✅ 再次清理显存




from flask import Flask, request, send_file
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from peft import PeftModel
from PIL import Image, ImageEnhance
import cv2
import numpy as np
import gc
import io

app = Flask(__name__)


from flask_cors import CORS  # 导入 CORS

app = Flask(__name__)
CORS(app)  # 启用 CORS，允许所有来源的请求（可根据实际需求配置）


# ==== 配置路径 ====
pretrained_model = "stablediffusionapi/cyberrealistic-41"
lora_weights_path = "./SD/Brad/logs/checkpoint-last"

# ==== 清理显存（加载前） ====
torch.cuda.empty_cache()

# ==== 加载 Tokenizer ====
tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")

# ==== 加载 base 模型组件 ====
text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")

# ==== 加载 LoRA 权重 ====
text_encoder = PeftModel.from_pretrained(text_encoder, f"{lora_weights_path}/text_encoder").merge_and_unload()
unet = PeftModel.from_pretrained(unet, f"{lora_weights_path}/unet").merge_and_unload()

# ==== 构建 Pipeline ====
pipe = StableDiffusionPipeline.from_pretrained(
    pretrained_model,
    text_encoder=text_encoder,
    unet=unet,
    torch_dtype=torch.float16,
    safety_checker=None,
).to("cuda")


@app.route('/generate', methods=['POST'])
def generate_image():
    prompt = request.form.get('prompt')
    if not prompt:
        return "Missing prompt", 400

    # ==== 推理并保存 ====
    with torch.autocast("cuda"):
        image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]

    # ==== 清晰化处理 ====
    # 转换为 OpenCV 图像格式进行处理
    image_cv = np.array(image)
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)

    # --- 步骤 1: 去噪声 (中值滤波) ---
    denoised_image = cv2.medianBlur(image_cv, 3)

    # --- 步骤 2: 锐化 ---
    sharpen_kernel = np.array([[-1, -1, -1],
                               [-1,  9, -1],
                               [-1, -1, -1]])

    sharpened_image = cv2.filter2D(denoised_image, -1, sharpen_kernel)

    # 转换为 PIL 格式进行保存
    sharpened_image_pil = Image.fromarray(cv2.cvtColor(sharpened_image, cv2.COLOR_BGR2RGB))

    # --- 步骤 3: 调整对比度 (可选) ---
    enhancer = ImageEnhance.Contrast(sharpened_image_pil)
    sharpened_image_pil = enhancer.enhance(1.5)  # 增加对比度

    # 将图像保存到内存中的缓冲区
    img_byte_arr = io.BytesIO()
    sharpened_image_pil.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)

    # ==== 清理变量 + 回收内存 ====
    del image, sharpened_image_pil
    gc.collect()
    torch.cuda.empty_cache()  # ✅ 再次清理显存

    return send_file(img_byte_arr, mimetype='image/png')


if __name__ == '__main__':
    app.run(debug=True)
    