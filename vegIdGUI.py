from keras.models import load_model
import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing import image
import tkinter as tk
import PIL.Image, PIL.ImageTk
import visualkeras

# Load the model
model = load_model(os.path.join('models', 'vegIDmodel.keras'))
model.summary()

#Model Evaluation of entire test dataset
from tensorflow.keras.preprocessing.image import ImageDataGenerator
imageGen = ImageDataGenerator(rescale=1./255)
test_data = imageGen.flow_from_directory(
    'Vegetable Images/test',
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical')

test_loss, test_accuracy = model.evaluate(test_data)
test_loss = round(test_loss*100, 2)
test_accuracy = round(test_accuracy*100, 2)

with open('model_performance.txt', 'w') as f:
    f.write(f'Test Loss: {test_loss}%, Test Accuracy: {test_accuracy}%\n')

#Visualize the model architecture and save as PNG
visualkeras.layered_view(model, to_file='model_architecture.png', legend=True)

# Get class names
class_names = os.listdir('Vegetable Images/test/')
class_names.sort()

#Single Image Prediction Function
def generate_prediction(image_path, actual_label):
    # Load and preprocess the image
    test_img = image.load_img(image_path, target_size=(150, 150))
    test_img_arr = image.img_to_array(test_img)/255.0
    test_img_input = test_img_arr.reshape((1, test_img_arr.shape[0], test_img_arr.shape[1], test_img_arr.shape[2]))

    # Make prediction
    predicted_label = np.argmax(model.predict(test_img_input))
    predicted_vegetable = class_names[predicted_label]

    #Prediction Confidence Score
    prediction_confidence = np.max(model.predict(test_img_input)) * 100

    print(f"Predicted Vegetable: {predicted_vegetable}, Actual Vegetable: {actual_label}, Confidence: {prediction_confidence:.2f}%")
    return predicted_vegetable, actual_label, prediction_confidence

# GUI Setup
root = tk.Tk()
root.title("Vegetable Image Classifier")
root.geometry("400x400")
root.configure(bg="#000000")
root.resizable(False, False)

#Add a label
label = tk.Label(root, text="Vegetable Image Classifier",fg= "white" , font=("Inter", 16, "bold"), bg="#000000")
label.pack(pady=20)

#Create Text Widget to display results
text_widget = tk.Text(root, height=3, width=50, font=("Inter", 12, "bold"), bg="#808080", fg="#000000")
text_widget.tag_configure("center", justify='center')
text_widget.pack(pady=10)

#Image label
image_label = tk.Label(root, image=None, bg="#000000")
image_label.pack(pady=10)

#Add a file upload
def select_file():
    from tkinter import filedialog
    file_path = filedialog.askopenfilename()
    file_dir_path = os.path.dirname(file_path)
    file_dir_name = os.path.basename(file_dir_path)
    title="Select an Image",
    filetypes=("Image files", "*.jpg *.jpeg")
    if file_path:
        print(f"Selected file: {file_path} in directory: {file_dir_name}")
        return file_path, file_dir_name
    else:
        print("No file selected")


#Add Button functionality
def on_button_click():
    image_path, image_class = select_file()
    if image_path:
        predicted_vegetable, actual_label, prediction_confidence = generate_prediction(image_path, image_class)
        result = f"Predicted: {predicted_vegetable}\nActual: {actual_label}\nConfidence: {prediction_confidence:.2f}%"
        veg_photo = PIL.Image.open(image_path)
        veg_photo = PIL.ImageTk.PhotoImage(veg_photo.resize((150, 150)))
        text_widget.delete(1.0, tk.END)
        text_widget.insert(tk.END, result)
        display_image(veg_photo)
        text_widget.tag_add("center", "1.0", "end")
        
#Add a button
button = tk.Button(root, text="Upload Image", command = on_button_click, font=("Inter", 14, "bold"), bg="#808080", fg="black", padx=10, pady=5)
button.pack(pady=10)

def display_image(img):
    image_label.configure(image=img)
    image_label.image = img  # Keep a reference to avoid garbage collection

#Starts the GUI event loop
root.mainloop()

