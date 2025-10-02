import torch
from torchvision import transforms
from PIL import Image
from model import get_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "checkpoints/busi_resnet18.pth"
classes = ["benign", "malignant", "normal"]  # same order as training

#load the model
model = get_model(num_classes=len(classes))
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# process image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

#prediction
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)  # add batch dim
    with torch.no_grad():
        output = model(image)
        _, pred = output.max(1)
    print(f"Predicted class for {image_path}: {classes[pred.item()]}")

predict_image("../data/BUSI_split/val/benign/benign (4)_mask_1.png")
predict_image("../data/BUSI_split/val/benign/benign (210).png")
predict_image("../data/BUSI_split/val/benign/benign (39).png")
