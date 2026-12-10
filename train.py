from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import pandas as pd
import matplotlib.pyplot as plt

# Load and preprocess the data
classes = ["cats", "dogs", "elephants", "human", "Peacock", "pigs"]  # Replace with your class names
image_size = (224, 224)
batch_size = 32
train_generator = None
validation_generator = None
data_dir = ''
epochs = 20
History = None

def buildModel():
    #Convolution Neural Network
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    predictions = Dense(len(classes), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    for layer in base_model.layers:
        layer.trainable = False

    model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["accuracy"])
    print(model.summary())
    return model

#1
def loadDataForTraining(workingDir:str):
    global data_dir
    data_dir = f'{workingDir}/dataset/'
#2
def processDataForTraining():
    global train_generator
    global validation_generator
    #We normalize the images to a standard size and create a series of batch
    datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2,
    )
    train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=image_size,
    class_mode="categorical",
    classes=classes,
    batch_size=batch_size,
    subset="training",
    )
    validation_generator = datagen.flow_from_directory(
        data_dir,
        target_size=image_size,
        class_mode="categorical",
        classes=classes,
        batch_size=batch_size,
        subset="validation",
    )
    print("Data has been processed")

#3
def trainTheModel():
  print("Started Training Model")
  global MODEL,History
  History = MODEL.fit(train_generator, epochs=epochs, validation_data=validation_generator)

#4
def evaluateModel():
    evaluation = MODEL.evaluate(validation_generator)

    print("Evaluation Loss:", evaluation[0])
    print("Evaluation Accuracy:", evaluation[1])
    # summarize history for accuracy
    pd.DataFrame(History.history)[['accuracy','val_accuracy']].plot()
    plt.title("Accuracy")
    plt.show()

    # summarize history for loss
    pd.DataFrame(History.history)[['loss','val_loss']].plot()
    plt.title("Loss")
    plt.show()

#5
def saveModel():
  MODEL.save('SpeciesClassifier.keras')


MODEL = buildModel()

loadDataForTraining('.')
processDataForTraining()
trainTheModel()
evaluateModel()
saveModel()
exit()
