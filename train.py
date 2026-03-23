import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from model import get_model

class SentenceDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        s1 = self.df.iloc[idx]['sentence1']
        s2 = self.df.iloc[idx]['sentence2']
        label = self.df.iloc[idx]['label']

        encoding = self.tokenizer(
            s1, s2,
            padding='max_length',
            truncation=True,
            max_length=64,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label)
        }

# Load data
df = pd.read_csv("data/train.csv")
tokenizer, model = get_model()

dataset = SentenceDataset(df, tokenizer)
loader = DataLoader(dataset, batch_size=2)

optimizer = AdamW(model.parameters(), lr=2e-5)

# Training loop
model.train()
for epoch in range(2):
    for batch in loader:
        optimizer.zero_grad()

        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels']
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} done")

torch.save(model.state_dict(), "model.pt")
