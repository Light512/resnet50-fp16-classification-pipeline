import os
import shutil
import random
from sklearn.model_selection import train_test_split

def split_data(source_dir='ABC', target_dir='Data', train_ratio=0.8, seed=42):
    random.seed(seed)
    class_names = os.listdir(source_dir)

    for class_name in class_names:
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        images = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        total_images = len(images)

        train_class_dir = os.path.join(target_dir, 'train', class_name)
        test_class_dir = os.path.join(target_dir, 'test', class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        if total_images < 50:
            for img in images:
                img_path = os.path.join(class_path, img)
                shutil.copy2(img_path, os.path.join(train_class_dir, img))
                shutil.copy2(img_path, os.path.join(test_class_dir, img))
            print(f"Class '{class_name}' has < 50 images. Copied {total_images} to both train and test.")
        else:
            train_imgs, test_imgs = train_test_split(images, train_size=train_ratio, random_state=seed)

            for img in train_imgs:
                shutil.copy2(os.path.join(class_path, img), os.path.join(train_class_dir, img))
            for img in test_imgs:
                shutil.copy2(os.path.join(class_path, img), os.path.join(test_class_dir, img))
            
            print(f"Class '{class_name}': {len(train_imgs)} train, {len(test_imgs)} test images")

if __name__ == "__main__":
    split_data()
