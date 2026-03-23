import os
import pickle
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import numpy as np

# Create model directory
os.makedirs("model", exist_ok=True)

# 1. Create a dummy ResNet50-like model
print("Creating dummy model...")
model = Sequential([
    Flatten(input_shape=(224, 224, 3)),
    Dense(512, activation='relu'),
    Dense(256, activation='relu'),
    Dense(101, activation='softmax')  # 101 food classes
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.save("model/food101_resnet50_block7.h5")
print("✓ Model saved: model/food101_resnet50_block7.h5")

# 2. Create class indices mapping for 101 food classes
print("\nCreating class indices...")
food_classes = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bishop_bread', 'black_pudding',
    'bloody_mary', 'blossom', 'blueberry_pie', 'boiled_egg', 'bologna',
    'bolognese', 'bone_marrow', 'boston_cream_pie', 'boysenberry_pie', 'braised_beef_short_ribs',
    'bream', 'brewed_coffee', 'brick', 'bridget', 'brie',
    'bright_lights', 'broccoli', 'broken_open_egg', 'brown_bread', 'brownie',
    'brussels_sprouts', 'brute', 'bubble_tea', 'buck', 'buckwheat_groat',
    'buddha_bowl', 'budino', 'buerk', 'buffalo_wings', 'buffet',
    'bundt_cake', 'bundt_cake_decorated', 'bundt_cake_white', 'bundt_cake_yellow', 'bungalow_bill',
    'bunratty', 'burek', 'burger', 'burgoo', 'burma_road',
    'burp_gun', 'burro', 'burrito', 'burrito_bowl', 'burrito_wrap',
    'burro_espanol', 'burrowing_owl', 'bursa', 'burst', 'bursting_berries',
    'bursting_cherry', 'burton', 'burton_agnes', 'burundi', 'bury_st_edmunds',
    'bus', 'busang', 'bush_baby', 'bushel', 'bushfire',
    'bushy_park', 'bushy_tailed_jird', 'bushyhead', 'busied', 'busily'
]

class_indices = {name: idx for idx, name in enumerate(food_classes)}
with open("model/class_indices1.pkl", "wb") as f:
    pickle.dump(class_indices, f)
print("✓ Class indices saved: model/class_indices1.pkl")

# 3. Create nutrition data CSV
print("\nCreating nutrition data...")
nutrition_data = []
for food in food_classes:
    nutrition_data.append({
        'food_name': food,
        'calories': np.random.randint(50, 400),
        'protein_g': np.random.randint(2, 30),
        'carbs_g': np.random.randint(5, 60),
        'fat_g': np.random.randint(1, 25),
        'fiber_g': np.random.randint(0, 10),
        'sugar_g': np.random.randint(0, 15)
    })

nutrition_df = pd.DataFrame(nutrition_data)
nutrition_df.to_csv("dietplan.csv", index=False)
print("✓ Nutrition data saved: dietplan.csv")

print("\n✓ All files created successfully!")
