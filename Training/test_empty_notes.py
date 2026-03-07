import torch
import numpy as np
from models import DrumOnsetCNN, DrumClassifierCNN

onset = DrumOnsetCNN()
onset.load_state_dict(torch.load("checkpoints/onset_best.pt", map_location="cpu", weights_only=True))
onset.eval()

# Let's see what it predicts for random normal noise (like real spectrogram variations)
np.random.seed(0)
fake_mel = np.random.uniform(0.0, 1.0, (100, 128)).astype(np.float32)

with torch.no_grad():
    tensor_input = torch.from_numpy(fake_mel).unsqueeze(0).unsqueeze(0) # [1, 1, 100, 128]
    # our model processes time steps as convolutions. 
    # But wait, our python model expects [batch, 1, time_ctx=15, 128] 
    # Wait, time_ctx=15? 

print(onset.conv1.weight.shape)
