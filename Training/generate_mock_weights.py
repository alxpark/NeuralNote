import torch
import torch.nn as nn
from models import DrumOnsetCNN, DrumClassifierCNN
import os

os.makedirs("checkpoints", exist_ok=True)

# 1. Onset Model
onset = DrumOnsetCNN()
# Setting bias of dense layer high so sigmoid(dense(x)) -> large -> ~0.9
nn.init.constant_(onset.dense.bias, 2.0)
nn.init.constant_(onset.conv1.weight, 0.1)
nn.init.constant_(onset.conv2.weight, 0.1)
torch.save(onset.state_dict(), "checkpoints/onset_best.pt")

# 2. Classifier Model
cls = DrumClassifierCNN()
# Setting all biases to 2.0 so all classes look probable (for testing)
nn.init.constant_(cls.dense.bias, 2.0)
nn.init.constant_(cls.conv1.weight, 0.1)
nn.init.constant_(cls.conv2.weight, 0.1)
torch.save(cls.state_dict(), "checkpoints/class_best.pt")

# 3. Velocity Model
vel = DrumClassifierCNN()
# Velocity around 0.8
nn.init.constant_(vel.dense.bias, 1.5)
nn.init.constant_(vel.conv1.weight, 0.1)
nn.init.constant_(vel.conv2.weight, 0.1)
torch.save(vel.state_dict(), "checkpoints/vel_best.pt")

print("Created mock weights with high biases!")
