import torch
from models import DrumOnsetCNN, DrumClassifierCNN

onset = DrumOnsetCNN()
onset.load_state_dict(torch.load("checkpoints/onset_best.pt", map_location="cpu", weights_only=True))
onset.eval()
print(f"Onset prediction: {onset(torch.ones(1, 1, 15, 128) * 0.8)[0,0].item():.4f}")
