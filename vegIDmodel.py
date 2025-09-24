'''https://www.researchgate.net/publication/352846889_DCNN-Based_Vegetable_Image_Classification_Using_Transfer_Learning_A_Comparative_Study data source'''
# All images are 244x244 .jpg files of various vegetables sorted into folders by vegetable type

import tensorflow as tf
import os
from tensorflow import keras
import numpy as np

#Deep Learning model
# Load datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
imageGen = ImageDataGenerator(rescale=1./255)
train_data = imageGen.flow_from_directory(
    'Vegetable Images/train',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical')

validation_data = imageGen.flow_from_directory(
    'Vegetable Images/validation',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical')

from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout

# Model architecture
model = Sequential([
    Conv2D(filters=32, kernel_size=3, strides = 1, padding="same", activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D((2)),
    Conv2D(filters=64, kernel_size=3, strides = 1, padding="same", activation='relu'),
    MaxPooling2D((2)),
    Flatten(),
    Dense(units=128, activation='relu'),
    Dropout(0.25),
    Dense(units=128, activation='relu'),
    Dropout(0.25),
    Dense(units=15, activation='softmax'),  # Assuming 15 classes
])

model.summary()
# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


# Training
early_stopping = tf.keras.callbacks.EarlyStopping(patience=5)
hist = model.fit(train_data, 
                 validation_data=validation_data,
                 steps_per_epoch=15000//32, # divides the number of training images by the batch size
                 validation_steps=3000//32, #divides the number of validation images by the batch size
                 epochs=100, 
                 callbacks=[early_stopping])


#Plotting training accuracy and loss
import matplotlib.pyplot as plt

fig = plt.figure()
plt.plot(hist.history['loss'], color='blue', label='loss')
plt.plot(hist.history['val_loss'], color='orange', label='val_loss')
fig.suptitle('Loss', fontsize=20)
plt.legend(loc="upper left")
plt.savefig('loss.png')

fig = plt.figure()
plt.plot(hist.history['accuracy'], color='blue', label='accuracy')
plt.plot(hist.history['val_accuracy'], color='orange', label='val_accuracy')
fig.suptitle('Accuracy', fontsize=20)
plt.legend(loc="upper left")
plt.savefig('accuracy.png')

# Save the model
model.save(os.path.join('models', 'vegIDmodel.keras'))


