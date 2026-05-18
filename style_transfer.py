import torch
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.models import vgg19, VGG19_Weights
from PIL import Image

# Device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Load Image Function
# ---------------------------
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((400, 400)),
        transforms.ToTensor()
    ])

    image = transform(image).unsqueeze(0)
    return image.to(device)

# Load images
content = load_image("content.jpg")
style = load_image("style.jpg")

# ---------------------------
# Load Pretrained VGG19 (NEW METHOD)
# ---------------------------
vgg = vgg19(weights=VGG19_Weights.DEFAULT).features.to(device).eval()

# Loss function
mse = torch.nn.MSELoss()

# Target image (start from content image)
target = content.clone().requires_grad_(True)

# Optimizer
optimizer = optim.Adam([target], lr=0.003)

# ---------------------------
# Training Loop
# ---------------------------
print("Training started...")

for step in range(200):

    optimizer.zero_grad()

    # Extract features
    target_features = vgg(target)
    content_features = vgg(content)
    style_features = vgg(style)

    # Compute losses
    content_loss = mse(target_features, content_features)
    style_loss = mse(target_features, style_features)

    loss = content_loss + style_loss

    # Backpropagation
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}, Loss: {loss.item()}")

# ---------------------------
# Save Output Image
# ---------------------------
output = target.squeeze().cpu().detach()
output = transforms.ToPILImage()(output)
output.save("output.jpg")

print("DONE ✔ Style Transfer completed! Saved as output.jpg")