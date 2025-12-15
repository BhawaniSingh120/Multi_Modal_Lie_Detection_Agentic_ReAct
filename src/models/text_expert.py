import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

class TextExpert(nn.Module):
    def __init__(self, model_name="bert-base-uncased"):
        super(TextExpert, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
        
        # Freeze BERT layers
        for param in self.bert.parameters():
            param.requires_grad = False
            
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), # BERT base hidden size is 768
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use CLS token embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :] # (Batch, 768)
        
        return self.classifier(cls_embedding)

if __name__ == "__main__":
    # Test
    model = TextExpert()
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    text = "I am telling the truth."
    inputs = tokenizer(text, return_tensors="pt")
    output = model(inputs["input_ids"], inputs["attention_mask"])
    print(f"Text Output: {output.item()}")
