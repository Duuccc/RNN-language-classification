import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from train import all_losses

plt.figure()
plt.plot(all_losses)
plt.show()