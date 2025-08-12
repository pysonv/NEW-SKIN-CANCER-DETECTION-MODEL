import os
import shutil
from sklearn.model_selection import train_test_split
import glob

# Define paths
base_dir = 'skin_cancer_detection/data/processed'
original_train_dir = os.path.join(base_dir, 'train')
original_val_dir = os.path.join(base_dir, 'val')

# New directories for the split
new_base_dir = 'skin_cancer_detection/data/split_data'
new_train_dir = os.path.join(new_base_dir, 'train')
new_val_dir = os.path.join(new_base_dir, 'val')

# Create a temporary directory to merge all data
temp_all_data_dir = os.path.join(new_base_dir, 'all_data')

def gather_all_files():
    """Gather all files from original train and val directories into one temp folder."""
    if os.path.exists(temp_all_data_dir):
        shutil.rmtree(temp_all_data_dir)
    os.makedirs(temp_all_data_dir)

    all_files = []
    source_dirs = [original_train_dir, original_val_dir]
    
    print("Gathering files...")
    for source_dir in source_dirs:
        for class_name in os.listdir(source_dir):
            class_dir = os.path.join(source_dir, class_name)
            if os.path.isdir(class_dir):
                dest_class_dir = os.path.join(temp_all_data_dir, class_name)
                os.makedirs(dest_class_dir, exist_ok=True)
                for f in os.listdir(class_dir):
                    shutil.copy(os.path.join(class_dir, f), dest_class_dir)
    print("File gathering complete.")

def split_data():
    """Split the gathered data into new train and validation sets."""
    print("Splitting data...")
    # Remove old directories if they exist
    if os.path.exists(new_train_dir):
        shutil.rmtree(new_train_dir)
    if os.path.exists(new_val_dir):
        shutil.rmtree(new_val_dir)

    os.makedirs(new_train_dir)
    os.makedirs(new_val_dir)

    images = []
    labels = []

    for class_name in os.listdir(temp_all_data_dir):
        class_dir = os.path.join(temp_all_data_dir, class_name)
        if os.path.isdir(class_dir):
            for img_path in glob.glob(os.path.join(class_dir, '*.jpg')):
                images.append(img_path)
                labels.append(class_name)

    # Perform a stratified split
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )

    def copy_files(file_list, label_list, destination_dir):
        for file_path, label in zip(file_list, label_list):
            dest_class_dir = os.path.join(destination_dir, label)
            os.makedirs(dest_class_dir, exist_ok=True)
            shutil.copy(file_path, dest_class_dir)

    copy_files(X_train, y_train, new_train_dir)
    copy_files(X_val, y_val, new_val_dir)

    print(f"New training set size: {len(X_train)}")
    print(f"New validation set size: {len(X_val)}")
    print("Data splitting complete.")

if __name__ == '__main__':
    gather_all_files()
    split_data()
    # Clean up the temporary directory
    shutil.rmtree(temp_all_data_dir)
    print("Cleaned up temporary directory.")
