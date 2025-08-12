import torch
import torch.optim as optim
import torch.nn as nn
from skin_cancer_detection.src.model import SkinCancerDetector
from skin_cancer_detection.src.train import get_data_loaders, get_class_weights, FocalLoss
import argparse
import os

def train_final(args):
    print("Starting final model training...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Note: We are combining train and val directories for the final training
    combined_data_dir = 'skin_cancer_detection/data/split_data'

    dataloaders, image_datasets = get_data_loaders(args.train_dir, args.val_dir, args.batch_size)
    combined_dataset = torch.utils.data.ConcatDataset([image_datasets['train'], image_datasets['val']])
    full_dataset_loader = torch.utils.data.DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    print(f"Loaded {len(combined_dataset)} images for final training.")

    detector = SkinCancerDetector(num_classes=9, fine_tune=args.fine_tune)
    model = detector.build_model()
    model.to(device)

    class_weights = get_class_weights(args.train_dir, device)
    criterion = FocalLoss(alpha=class_weights, gamma=2)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)

    model.train()
    for epoch in range(args.epochs):
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in full_dataset_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(full_dataset_loader.dataset)
        epoch_acc = running_corrects.double() / len(full_dataset_loader.dataset)

        print(f'Epoch [{epoch+1}/{args.epochs}] Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.2%}')

    print("\n--------------------------------------------------")
    print(f"Final training complete. Model saved to {args.model_path}")
    torch.save(model.state_dict(), args.model_path)
    print("--------------------------------------------------")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the final skin cancer detection model on the full dataset.')
    parser.add_argument('--train_dir', type=str, default='skin_cancer_detection/data/split_data/train', help='Path to original training data')
    parser.add_argument('--val_dir', type=str, default='skin_cancer_detection/data/split_data/val', help='Path to original validation data')
    parser.add_argument('--model_path', type=str, default='final_model.h5', help='Path to save final model file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs for training')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--fine_tune', action='store_true', help='Enable fine-tuning of the model')
    args = parser.parse_args()
    
    train_final(args)
