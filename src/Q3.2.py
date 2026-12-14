"""
Run with: python Q3.2.py > Q3.2_terminal_output.txt
This saves all terminal output to Q3.2_terminal_output.txt
"""

import os
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Read data
data_dir = ".."

class_names = ["ok_front", "def_front"]

labels = {class_name: i for i, class_name in enumerate(class_names)}

data_dirs = {
    class_name: os.path.join(data_dir, "castingimagedata", class_name)
    for class_name in class_names
}

print(labels)


def count_images(directory):
    return sum(
        1
        for filename in os.listdir(directory)
        if filename.lower().endswith((".jpg", ".png", ".jpeg"))
    )


train_counts = [count_images(data_dirs[class_name]) for class_name in class_names]

print("Training Images:", dict(zip(class_names, train_counts)))
print("Total Training Images:", sum(train_counts))

mm = 100
transform = transforms.Compose(
    [
        transforms.Resize((mm, mm)),
        transforms.ToTensor(),
    ]
)


def load_data(data_dir, transform, label):
    images, labels_list = [], []
    for filename in os.listdir(data_dir):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            try:
                img = Image.open(os.path.join(data_dir, filename)).convert("RGB")
                images.append(transform(img))
                labels_list.append(label)
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
    return torch.stack(images), torch.tensor(labels_list) if images else (None, None)


X_data, y_data = zip(
    *[
        load_data(data_dirs[class_name], transform, labels[class_name])
        for class_name in class_names
    ]
)

X_data = torch.cat([x for x in X_data if x is not None])
y_data = torch.cat([y for y in y_data if y is not None])

X_data = X_data.numpy()
y_data = y_data.numpy()

x = X_data
y = y_data
x = x[:, 0, :, :]  # Take only the first channel
x = np.reshape(x, [x.shape[0], x.shape[1] * x.shape[2]])

print("=" * 10)

# Initialize Stratified K-Fold cross-validation to preserve class distribution
kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Lists to store accuracy results for each fold
original_scores = []  # KNN result using the original data
pca_scores = []  # KNN result using the 100 new features from PCA

# Variable to store visualization data from first fold
visualizetion = None


# Perform stratified k-fold cross-validation
for fold, (train_idx, test_idx) in enumerate(kf.split(x, y)):
    print(f"fold {fold+1}")

    # Split data into training and test sets for current fold
    X_train, X_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Train KNN classifier on raw data
    knn_original = KNeighborsClassifier(n_neighbors=3)
    knn_original.fit(X_train, y_train)
    y_pred_original = knn_original.predict(X_test)
    accuracy_original = accuracy_score(y_test, y_pred_original)
    original_scores.append(accuracy_original)

    # Center the data by subtracting the mean
    X_mean = np.mean(X_train, axis=0)
    X_train_centralized = X_train - X_mean
    X_test_centralized = X_test - X_mean

    # Apply PCA to reduce dimensionality to 100 components
    pca1 = PCA(n_components=100)
    # Fit PCA on training data and transform both training and test data
    X_train_centralized_pca = pca1.fit_transform(X_train_centralized)
    X_test_normalized_pca = pca1.transform(X_test_centralized)

    # Train KNN classifier using the 100 new features from PCA
    knn_pca = KNeighborsClassifier(n_neighbors=3)
    knn_pca.fit(X_train_centralized_pca, y_train)
    y_pred_pca = knn_pca.predict(X_test_normalized_pca)
    accuracy_centralized_pca = accuracy_score(y_test, y_pred_pca)
    pca_scores.append(accuracy_centralized_pca)

    # Store visualization data from the first fold
    if fold == 0:
        visualizetion = {
            "X_mean": X_mean,
            "X_train_centralized_pca": X_train_centralized_pca,
            "centralized_pca_components": pca1.components_,
        }

    # Print accuracy results for current fold
    print(f"Raw Data Accuracy: {accuracy_original:.4f}")
    print(f"PCA Accuracy: {accuracy_centralized_pca:.4f}")
    print()

# Print all fold results
print(f"Raw Data Accuracies: {original_scores}")
print(f"PCA Accuracies: {pca_scores}")

# Calculate and print average accuracies
print(f"Raw Data Average Accuracy: {np.mean(original_scores):.4f}")
print(f"PCA Average Accuracy: {np.mean(pca_scores):.4f}")


# Reconstruct image from PCA components for visualization
# Reverse the PCA transformation to reconstruct the image
Xhat_centralized = (
    np.dot(
        visualizetion["X_train_centralized_pca"],
        visualizetion["centralized_pca_components"][:100, :],
    )
    + visualizetion["X_mean"]
)

# Create side-by-side visualization comparing original and PCA-reconstructed image
f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(10, 5))

plt.suptitle("PCA Image Reconstruction Comparison", fontsize=16, fontweight='bold')

# Display original image
ax1.imshow(X_train[0].reshape(100, 100), cmap="gray")
ax1.set_title("Original Image", fontweight='bold')
ax1.set_xlabel("100×100 pixels")

# Display PCA-reconstructed image
ax2.imshow(Xhat_centralized[0].reshape(100, 100), cmap="gray")
ax2.set_title("PCA Reconstruction", fontweight='bold')
ax2.set_xlabel("100×100 pixels")

# Save and display the visualization
plt.savefig("./Q3.2_pca_reconstruction_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
