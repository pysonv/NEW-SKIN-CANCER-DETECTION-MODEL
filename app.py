import os
import io
import base64
import torch
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, render_template, jsonify
from torchvision import transforms
from skin_cancer_detection.src.model import SkinCancerDetector
from skin_cancer_detection.src.visualize import GradCAM

# Initialize Flask app
app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads/'
MODEL_PATH = 'final_model.h5'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Load Model ---
def load_model():
    """Load the trained EfficientNet-B4 model."""
    detector = SkinCancerDetector(num_classes=9, fine_tune=True)
    model = detector.build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model, detector.class_names

model, class_names = load_model()

# --- Cancer Descriptions ---
CANCER_DESCRIPTIONS = {
    'Actinic Keratosis': 'A rough, scaly patch on the skin that develops from years of exposure to the sun. It is most commonly found on the face, lips, ears, back of your hands, forearms, scalp or neck. Also known as solar keratosis, an actinic keratosis enlarges slowly and usually causes no signs or symptoms other than a patch or spot on your skin. It can take years for an actinic keratosis to develop. Most actinic keratoses are precancerous.',
    'Basal Cell Carcinoma': 'A type of skin cancer that begins in the basal cells. Basal cells produce new skin cells as old ones die off. Basal cell carcinoma often appears as a slightly transparent bump on the skin, though it can take other forms. It occurs most often on areas of the skin that are exposed to the sun, such as your head and neck.',
    'Benign Keratosis': 'A common type of noncancerous (benign) skin growth. They often appear in middle-aged and older adults. Seborrheic keratoses usually are brown, black or light tan. The growths look waxy, scaly and slightly raised. They usually appear on the head, neck, chest or back.',
    'Dermatofibroma': 'A common benign skin nodule. It is a small, firm bump that is most often found on the lower legs of adults. The cause of dermatofibromas is not known. They may be caused by a minor injury, such as an insect bite, splinter, or pimple. They are harmless and rarely require treatment.',
    'Melanocytic Nevi': 'Commonly known as moles, these are benign neoplasms of melanocytes. They can be present at birth (congenital nevi) or appear later in life (acquired nevi). While most moles are harmless, some can develop into melanoma. It is important to monitor moles for any changes in size, shape, color, or texture.',
    'Melanoma': 'The most serious type of skin cancer, develops in the cells (melanocytes) that produce melanin — the pigment that gives your skin its color. Melanoma can also form in your eyes and, rarely, inside your body, such as in your nose or throat. The exact cause of all melanomas isn\'t clear, but exposure to ultraviolet (UV) radiation from sunlight or tanning lamps and beds increases your risk of developing melanoma.',
    'Squamous Cell Carcinoma': 'A common form of skin cancer that develops in the squamous cells that make up the middle and outer layers of the skin. Squamous cell carcinoma is usually not life-threatening, though it can be aggressive. Untreated, squamous cell carcinoma of the skin can grow large or spread to other parts of your body, causing serious complications.',
    'T-cell lymphoma': 'A rare cancer that begins in T-cells, which are a type of white blood cell. T-cell lymphoma can affect the skin, causing rash-like redness, and sometimes tumors. It is a type of non-Hodgkin\'s lymphoma.',
    'Vascular Lesion': 'Generally benign lesions of the skin and underlying tissues, which are composed of vascular structures. They can range from common birthmarks like port-wine stains to more complex tumors. While most are harmless, some can be associated with other medical conditions.'
}

# --- Image Transformations ---
def get_transform():
    """Get the image transformation pipeline."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

# --- Grad-CAM Visualization ---
def generate_gradcam_image(original_image, cam_tensor):
    """Generate and encode the Grad-CAM image."""
    heatmap = cam_tensor.cpu().numpy()
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)
    heatmap = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(original_image, 0.6, heatmap_color, 0.4, 0)
    
    # Convert to PIL Image and save to a byte buffer
    pil_img = Image.fromarray(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG')
    encoded_img = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return encoded_img

# --- Flask Routes ---
@app.route('/', methods=['GET'])
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        # Save the file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Prepare image
        image = Image.open(filepath).convert('RGB')
        transform = get_transform()
        input_tensor = transform(image).unsqueeze(0)

        # Get prediction
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            predicted_class = class_names[predicted_idx.item()]

        # Generate Grad-CAM
        target_layer = model.efficientnet.features[-1]
        grad_cam = GradCAM(model, target_layer)
        cam, _, _ = grad_cam.generate_cam(input_tensor)
        grad_cam.remove_hooks()

        # Create visualization
        original_cv_image = np.array(image)[:, :, ::-1].copy() # RGB to BGR for OpenCV
        gradcam_image_b64 = generate_gradcam_image(original_cv_image, cam)

        return jsonify({
            'prediction': predicted_class,
            'confidence': f"{confidence.item()*100:.2f}%",
            'gradcam_image': gradcam_image_b64,
            'description': CANCER_DESCRIPTIONS.get(predicted_class, 'No description available.')
        })

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
