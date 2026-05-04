import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns

sentence = ["I", "love", "deep", "learning"]
weights = torch.tensor([0.1, 0.3, 0.4, 0.2])

weights = F.softmax(weights, dim=0).numpy()

sns.heatmap([weights], annot=True, xticklabels=sentence, cmap="Blues")
plt.title("Attention Heatmap")
plt.show()
