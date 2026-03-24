import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
import time
from math import ceil

from model import rnn
from data import train_set

def train(rnn, training_data, n_epoch=10, n_batch_size=64, report_every=50, learning_rate=0.2, criterion=nn.NLLLoss()):
    current_loss = 0
    all_losses = []
    rnn.train()
    optimizer = optim.SGD(rnn.parameters(), lr = learning_rate)

    start = time.time()

    for iter in range(1, 1 + n_epoch):
        
        batches = list(range(len(training_data)))
        random.shuffle(batches)
        batches = np.array_split(batches, len(batches) // n_batch_size)

        for id, batch in enumerate(batches):
            
            batch_loss = 0
            for i in batch:
                (label_tensor, data_tensor, data_label, data_item) = training_data[i]
                output = rnn(data_tensor)
                loss = criterion(output, label_tensor)
                batch_loss += loss
            
            batch_loss.backward()
            nn.utils.clip_grad_norm_(rnn.parameters(), 3)
            optimizer.step()
            optimizer.zero_grad()

            current_loss += batch_loss.item() / len(batch)

        all_losses.append(current_loss / len(batches))
        if iter % report_every == 0:
            print(f"{iter} ({iter/n_epoch:.0%}): \t average batch loss = {all_losses[-1]}")
        current_loss = 0
    
    return all_losses

start = time.time()
all_losses = train(rnn, train_set, n_epoch=27, learning_rate=0.15, report_every=5)
end = time.time()
print(f"Training took {end - start}s")