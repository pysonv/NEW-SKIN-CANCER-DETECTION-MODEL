import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

class SkinCancerModel(nn.Module):
    def __init__(self, num_classes, fine_tune=False):
        super(SkinCancerModel, self).__init__()
        self.efficientnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)

        # Freeze all parameters initially
        for param in self.efficientnet.parameters():
            param.requires_grad = False

        # Unfreeze later layers if fine-tuning
        if fine_tune:
            for param in self.efficientnet.features[-4:].parameters():
                param.requires_grad = True

        # Replace the classifier
        num_ftrs = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.efficientnet(x)

class SkinCancerDetector:
    def __init__(self, num_classes=9, fine_tune=False):
        self.num_classes = num_classes
        self.fine_tune = fine_tune
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Define the class names
        self.class_names = [
            'actinic keratosis',
            'basal cell carcinoma', 
            'dermatofibroma',
            'melanoma',
            'nevus',
            'pigmented benign keratosis',
            'seborrheic keratosis',
            'squamous cell carcinoma',
            'vascular lesion'
        ]
        
        # Define image transformations
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def build_model(self):
        """Build and return the model"""
        self.model = SkinCancerModel(self.num_classes, self.fine_tune)
        self.model = self.model.to(self.device)
        return self.model
    
    def load_weights(self, model_path):
        """Load model weights from file"""
        if self.model is None:
            self.build_model()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
    
    def predict(self, image_path):
        """Predict the class of an image"""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        return {
            'class': self.class_names[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy()
        }
    
    def get_model(self):
        """Get the underlying PyTorch model for Grad-CAM visualization"""
        return self.model
