import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, utils
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import kagglehub

# 1. Завантаження та підготовка даних
print("Завантаження датасету...")
dataset_path = kagglehub.dataset_download("valentynsichkar/traffic-signs-preprocessed")

with open(os.path.join(dataset_path, 'train.pickle'), 'rb') as f:
    train_data = pickle.load(f)
    X_all = train_data['features']
    y_all = train_data['labels']

with open(os.path.join(dataset_path, 'test.pickle'), 'rb') as f:
    test_data = pickle.load(f)
    X_test_final = test_data['features']
    y_test_final = test_data['labels']

NUM_CLASSES = 43
IMG_SHAPE = (32, 32, 3)

X_all = X_all.astype("float32") / 255.0
X_test = X_test_final.astype("float32") / 255.0

y_all_cat = utils.to_categorical(y_all, NUM_CLASSES)
y_test_cat = utils.to_categorical(y_test_final, NUM_CLASSES)

# 3. Розбиття даних на навчальну, валідаційну і тестову підмножини
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all_cat, test_size=0.2, random_state=42, stratify=y_all
)

# 2. Аугментація даних
data_augmentation = models.Sequential([
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1)
])

# 4. Побудова моделей класифікації (Transfer Learning)
def build_transfer_model(base_model_class, model_name):
    base_model = base_model_class(
        weights='imagenet', 
        include_top=False, 
        input_shape=IMG_SHAPE
    )
    
    base_model.trainable = False
    
    model = models.Sequential([
        layers.Input(shape=IMG_SHAPE),
        data_augmentation,
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name=model_name)
    
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy", tf.keras.metrics.AUC(name='auc')]
    )
    return model

model_vgg19 = build_transfer_model(applications.VGG19, "VGG19_TL")
model_resnet152 = build_transfer_model(applications.ResNet152, "ResNet152_TL")

# 5. Відображення у TensorBoard та навчання 
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy', 
    patience=5, 
    restore_best_weights=True
)

print("\n--- Навчання VGG19 ---")
tb_vgg = tf.keras.callbacks.TensorBoard(log_dir="./logs/VGG19")
model_vgg19.fit(
    X_train, y_train, 
    epochs=25, 
    batch_size=128, 
    validation_data=(X_val, y_val), 
    callbacks=[early_stopping, tb_vgg]
)

print("\n--- Навчання ResNet152 ---")
tb_resnet = tf.keras.callbacks.TensorBoard(log_dir="./logs/ResNet152")
model_resnet152.fit(
    X_train, y_train, 
    epochs=25, 
    batch_size=128, 
    validation_data=(X_val, y_val), 
    callbacks=[early_stopping, tb_resnet]
)

# 6. Розрахунок оцінок якості на тестовій множині
loss_vgg, acc_vgg, auc_vgg = model_vgg19.evaluate(X_test, y_test_cat, verbose=0)
loss_res, acc_res, auc_res = model_resnet152.evaluate(X_test, y_test_cat, verbose=0)

print("\nРезультати VGG19 -> Accuracy:", round(acc_vgg, 4), "| AUC:", round(auc_vgg, 4))
print("Результати ResNet152 -> Accuracy:", round(acc_res, 4), "| AUC:", round(auc_res, 4))

# 7. Завантаження та розпізнавання зображення з тестової множини
best_model = model_resnet152 if acc_res > acc_vgg else model_vgg19

sample_idx = 15
sample_image = X_test[sample_idx]
true_label = np.argmax(y_test_cat[sample_idx])

predictions = best_model.predict(np.expand_dims(sample_image, axis=0))
predicted_label = np.argmax(predictions)

plt.imshow(sample_image)
plt.title(f"Істинний: {true_label} | Передбачений: {predicted_label} ({best_model.name})")
plt.axis('off')
plt.show()