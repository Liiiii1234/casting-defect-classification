"""
Run with: python Q3.4.py > Q3.4_terminal_output.txt
This saves all terminal output to Q3.4_terminal_output.txt
"""

import os
from PIL import Image
import torch
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Read data
print("======Importing data======")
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

print("x shape:", x.shape)
print("y shape:", y.shape)


print("======Configuring GPU ======")
# Check available GPUs
print("Num GPUs Available: ", len(gpus := tf.config.list_physical_devices("GPU")))
if gpus:
    try:
        # Enable memory growth if the first GPU is available
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("GPU memory growth enabled")
    except RuntimeError:
        print("Failed to enable GPU memory growth")
        pass


# Set random seed
seed = 42


# Function to build autoencoder model components
def build_autoencoder_components(input_dim, encoding_dim):
    # Input layer
    input_layer = Input(shape=(input_dim,), name="input")

    # Encoder layers
    encoded = Dense(1024, activation="relu", name="enc_dense1")(input_layer)
    encoded = BatchNormalization(name="enc_bn1")(encoded)
    encoded = Dropout(0.2, name="enc_dropout1", seed=seed)(encoded)

    encoded = Dense(512, activation="relu", name="enc_dense2")(encoded)
    encoded = BatchNormalization(name="enc_bn2")(encoded)
    encoded = Dropout(0.2, name="enc_dropout2", seed=seed)(encoded)

    encoded = Dense(256, activation="relu", name="enc_dense3")(encoded)
    encoded = BatchNormalization(name="enc_bn3")(encoded)

    # Bottleneck layer
    bottleneck = Dense(encoding_dim, activation="relu", name="bottleneck")(encoded)

    # Decoder layers
    decoded = Dense(256, activation="relu", name="dec_dense1")(bottleneck)
    decoded = BatchNormalization(name="dec_bn1")(decoded)
    decoded = Dropout(0.2, name="dec_dropout1")(decoded)

    decoded = Dense(512, activation="relu", name="dec_dense2")(decoded)
    decoded = BatchNormalization(name="dec_bn2")(decoded)
    decoded = Dropout(0.2, name="dec_dropout2")(decoded)

    decoded = Dense(1024, activation="relu", name="dec_dense3")(decoded)
    decoded = BatchNormalization(name="dec_bn3")(decoded)

    # Output layer
    output = Dense(input_dim, activation="sigmoid", name="output")(decoded)

    # Full autoencoder model
    autoencoder = Model(input_layer, output, name="autoencoder")

    # Encoder model for feature dimension reduction
    encoder = Model(inputs=autoencoder.input, outputs=bottleneck, name="encoder")

    # Compile autoencoder with MSE loss
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

    return encoder, autoencoder


print("======3-fold training======")

# Initialize Stratified K-Fold cross-validation to preserve class distribution
kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# List to store accuracy results for each fold
acc_results = []
# Variable to store data from the best fold for visualization
best_fold_data = None

# Perform stratified k-fold cross-validation
for fold, (train_idx, test_idx) in enumerate(kf.split(x, y)):
    print(f"Fold {fold+1}")

    # Split data into training and test sets for current fold
    X_train, X_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Check if data is already normalized
    max_val = np.max(X_train)
    min_val = np.min(X_train)
    print(f"Max value in X_train: {max_val}")
    print(f"Min value in X_train: {min_val}")
    if 0.9 <= max_val <= 1.0 and 0 <= min_val <= 0.1:
        print("Data appears to be normalized between 0 and 1.")
        X_train_scaled = X_train
        X_test_scaled = X_test
    else:
        print("WARNING: Data does not appear to be normalized between 0 and 1.")

    # Build autoencoder components
    encoder, autoencoder = build_autoencoder_components(
        input_dim=X_train_scaled.shape[1], encoding_dim=100
    )

    # Early stopping callback to prevent overfitting
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=0
    )

    # Train the autoencoder
    history = autoencoder.fit(
        X_train_scaled,
        X_train_scaled,
        epochs=50,
        batch_size=256,
        validation_data=(X_test_scaled, X_test_scaled),
        callbacks=[early_stopping],
        verbose=0,  # Silent training
    )

    # Extract encoded features using the trained encoder
    X_train_ae = encoder.predict(X_train_scaled, verbose=0)
    X_test_ae = encoder.predict(X_test_scaled, verbose=0)
    # Generate reconstructions for visualization
    X_test_reconstructed = autoencoder.predict(X_test_scaled, verbose=0)

    # Train KNN classifier on encoded features
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train_ae, y_train)
    # Make predictions on test set
    y_pred_ae = knn.predict(X_test_ae)

    # Calculate and store accuracy
    acc_results.append(current_acc := accuracy_score(y_test, y_pred_ae))

    # Store data from the best performing fold
    if current_acc == max(acc_results):
        best_fold_data = {
            "history": history.history,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
            "X_test_reconstructed": X_test_reconstructed,
            "y_test": y_test,
        }

    print(f"Fold{fold+1} Accuracy: {acc_results[fold]}")
    print()


print(f"Accuracies for Each Fold: {acc_results}")
print(f"Average Accuracy: {np.mean(acc_results)}")


print("======Visualization======")
# Extract data from the best fold for visualization
X_test_scaled = best_fold_data["X_test_scaled"]
X_test_reconstructed = best_fold_data["X_test_reconstructed"]
y_test = best_fold_data["y_test"]

# Calculate image dimensions for reshaping
img_dim = int(np.sqrt(X_test_scaled.shape[1]))

# Select one example from each class for visualization
unique_classes = np.unique(y_test)
selected_indices = []

for cls in unique_classes:
    cls_indices = np.where(y_test == cls)[0]
    selected = np.random.choice(cls_indices, 1, replace=False)
    selected_indices.extend(selected)


# Create visualization comparing original and reconstructed images
plt.figure(figsize=(9, 5))

for i, idx in enumerate(selected_indices):
    # Display original image
    plt.subplot(2, 2, i * 2 + 1)
    plt.imshow(X_test_scaled[idx].reshape(img_dim, img_dim), cmap="gray")
    plt.title(f"original (label: {y_test[idx]})", fontsize=10)
    plt.axis("off")

    # Display reconstructed image
    plt.subplot(2, 2, i * 2 + 2)
    plt.imshow(X_test_reconstructed[idx].reshape(img_dim, img_dim), cmap="gray")
    plt.title(f"reconstructed (label: {y_test[idx]})", fontsize=10)
    plt.axis("off")

plt.suptitle(
    "Comparison of the input and output of the autoencoder", fontsize=16, y=1.05
)
plt.tight_layout()

# Save and display the visualization
plt.savefig(
    "./Q3.4_autoencoder_input_output_comparison.png", dpi=300, bbox_inches="tight"
)
plt.show()

# Plot training and validation loss
# Extract training history from best fold
history = best_fold_data["history"]

# Plot training and validation loss
plt.figure(figsize=(10, 5))
plt.plot(history["loss"], label="Training Loss", linewidth=2)
plt.plot(history["val_loss"], label="Validation Loss", linewidth=2)
plt.title("Autoencoder Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save and display the visualization
plt.savefig("./Q3.4_training_and_validation_loss.png", dpi=300, bbox_inches="tight")
plt.show()
