


import torch
from model import Generator
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- تحميل الموديل ---
G = Generator().to(device)
#checkpoint = torch.load("gan_models.pth", map_location=device)
checkpoint = torch.load(r"E:\Gigs\001\DElivered\gan_models.pth", map_location=device)
G.load_state_dict(checkpoint['G_state_dict'])
G.eval()

# --- توليد صور جديدة ---
noise = torch.randn(16, 100, device=device)
with torch.no_grad():
    fake_imgs = G(noise)

grid = make_grid(fake_imgs, nrow=4, normalize=True)
plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
plt.axis("off")
plt.show()

