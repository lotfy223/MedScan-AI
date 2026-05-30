import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# ---- الموديل ----
class ChestCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 14), nn.Sigmoid()
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = ChestCNN()
model.load_state_dict(torch.load("chest_cnn.pth", map_location="cpu"))
model.eval()

disease_names = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration",
    "Mass","Nodule","Pneumonia","Pneumothorax","Consolidation",
    "Edema","Emphysema","Fibrosis","Pleural","Hernia"
]
disease_arabic = [
    "انخماص الرئة","تضخم القلب","سائل حول الرئة","ارتشاح رئوي",
    "كتلة / ورم","عقيدة رئوية","التهاب رئوي","هواء حول الرئة",
    "تصلب الرئة","وذمة رئوية","انتفاخ الرئة","تليف رئوي",
    "التهاب الجنبة","فتق الحجاب الحاجز"
]

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

def predict(image):
    if image is None:
        return "ارفع صورة الأول!"
    img_tensor = transform(Image.fromarray(image)).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)[0].numpy()
    results = sorted(zip(disease_names, disease_arabic, outputs),
                     key=lambda x: x[2], reverse=True)
    output = "## 🏥 نتيجة التشخيص\n\n"
    output += "### الأمراض الأكثر احتمالاً:\n"
    for en, ar, prob in results[:3]:
        bar   = int(prob * 20) * "█" + int((1-prob)*20) * "░"
        emoji = "🔴" if prob > 0.5 else "🟡" if prob > 0.3 else "🟢"
        output += f"{emoji} **{en}** ({ar})\n`{bar}` {prob*100:.1f}%\n\n"
    output += "---\n### كل الأمراض:\n"
    for en, ar, prob in results:
        emoji = "🔴" if prob > 0.5 else "🟡" if prob > 0.3 else "🟢"
        output += f"{emoji} {en}: {prob*100:.1f}%\n"
    return output

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(label="ارفع صورة أشعة الصدر هنا"),
    outputs=gr.Markdown(label="التشخيص"),
    title="🏥 MedScan AI — Chest X-Ray Analyzer",
    description="ارفع صورة أشعة صدر والموديل هيشخص 14 مرض مختلف",
    theme=gr.themes.Soft()
)

app.launch()
