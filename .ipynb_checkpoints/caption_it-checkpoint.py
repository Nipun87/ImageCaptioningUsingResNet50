import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import keras
import json
import pickle
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.preprocessing import image
from keras.models import Model
from keras.preprocessing.sequence import pad_sequences
from keras.optimizers import Adam
from nltk.translate.bleu_score import corpus_bleu

# Load the model
def custom_load_model(model_path):
    try:
        # Load the model without compiling it
        model = load_model(model_path, compile=False)
        
        # Recompile the model with the correct optimizer
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='categorical_crossentropy')
        
        return model
    except Exception as e:
        print(f"Error loading the model: {str(e)}")
        raise

# Load the model using the custom function
model = custom_load_model("model weights/model_9.h5")

# Load the ResNet50 model pre-trained on ImageNet
model_temp = ResNet50(weights="imagenet", input_shape=(224, 224, 3))
model_resnet = Model(model_temp.input, model_temp.layers[-2].output)

def preprocess_image(img):
    img = image.load_img(img, target_size=(224, 224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

def encode_image(img):
    img = preprocess_image(img)
    feature_vector = model_resnet.predict(img)
    feature_vector = feature_vector.reshape(1, feature_vector.shape[1])
    return feature_vector

# Load word_to_idx and idx_to_word mappings
with open("storage/word_to_idx.pkl", 'rb') as w2i:
    word_to_idx = pickle.load(w2i)

with open("storage/idx_to_word.pkl", 'rb') as i2w:
    idx_to_word = pickle.load(i2w)

def predict_caption(photo):
    in_text = "startseq"
    max_len = 35
    for i in range(max_len):
        sequence = [word_to_idx[w] for w in in_text.split() if w in word_to_idx]
        sequence = pad_sequences([sequence], maxlen=max_len, padding='post')

        ypred = model.predict([photo, sequence])
        ypred = ypred.argmax()
        word = idx_to_word[ypred]
        in_text += ' ' + word
        
        if word == 'endseq':
            break
        
    final_caption = in_text.split()
    final_caption = final_caption[1:-1]
    final_caption = ' '.join(final_caption)
    
    return final_caption

def caption_this_image(image_path):
    enc = encode_image(image_path)
    caption = predict_caption(enc)
    return caption

# # Example ground truth captions
# ground_truth_captions = {
#     'image1.jpg': ['a cat sitting on a sofa', 'a cat is resting on a couch'],
#     'image2.jpg': ['a dog playing with a ball', 'a dog is fetching a ball']
# }

# Test images
test_images = ['image1.jpg', 'image2.jpg']
predicted_captions = {}

# Generate captions
for img_id in test_images:
    caption = caption_this_image("C:/Users/nipun/Documents/image captioning/flickrdataset/Images/" + img_id)  # Adjust the path as necessary
    predicted_captions[img_id] = caption

# Prepare lists for references and hypotheses
references = []
hypotheses = []

for img_id in test_images:
    references.append([ground_truth_captions[img_id]])  # Wrap ground truth in a list for BLEU
    hypotheses.append(predicted_captions[img_id].split())  # Split the generated caption into words

# Calculate BLEU score
bleu_score = corpus_bleu(references, hypotheses)
print(f'BLEU Score: {bleu_score}')
