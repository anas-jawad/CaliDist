import torch  # Import the main PyTorch library
from torch import nn, optim  # Import neural network modules and optimizers
from torch.nn import functional as F  # Import PyTorch's functional interface
import torch.nn as nn
import torch.optim as optim

class temperature_scale():
    def __init__(self, validation_logits_tensor, validation_gold_labels, task='undefined'):
        self.task = task
        self.mscinli_class_to_int = {'contrasting': 0, 'reasoning': 1, 'entailment': 2, 'neutral': 3}
        self.mnli_class_to_int = {'neutral': 0, 'entailment': 1, 'contradiction': 2}
        self.yahoo_class_to_int = {"1":0, "2":1, "3":2, "4":3, "5":4, "6":5, "7":6, "8":7, "9":8, "10":9}
        self.temperature, self.before_temperature_nll, self.after_temperature_nll = self.set_temperature(validation_logits_tensor, validation_gold_labels)


    def temperature_scale(self, logits, temperature):
        return logits / temperature

    def set_temperature(self, validation_logits, validation_gold_labels, initial_temp=1.5):
        device = validation_logits.device

        temperature = nn.Parameter(torch.ones(1, device=device) * initial_temp)

        # Convert labels to integers if needed
        if self.task=='mscinli':
            validation_gold_labels = [self.mscinli_class_to_int.get(val, 99) for val in validation_gold_labels]
        elif self.task=='mnli':
            validation_gold_labels = [self.mnli_class_to_int.get(val, 99) for val in validation_gold_labels]
        elif self.task=='yahoo':
            validation_gold_labels = [self.yahoo_class_to_int.get(val, 99) for val in validation_gold_labels]
        validation_gold_labels = [int(val) for val in validation_gold_labels]
        validation_gold_labels = torch.tensor(validation_gold_labels, device=device, dtype=torch.int64)

        validation_logits = validation_logits.to(device, dtype=torch.float32)
        valid_logits = validation_logits
        valid_labels = validation_gold_labels

        print(valid_logits)
        print(valid_labels)

        # Use NLLLoss, which expects log-probabilities as input
        nll_criterion = nn.NLLLoss().to(device)

        print(f"Valid logits: {valid_logits}, Valid labels: {valid_labels}")
        before_temperature_nll = nll_criterion(
            torch.log_softmax(valid_logits, dim=0), valid_labels
        ).item()
        print('Before temperature - NLL: %.3f' % before_temperature_nll)

        optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)

        def eval():
            optimizer.zero_grad()
            scaled_logits = self.temperature_scale(valid_logits, temperature)
            log_probs = torch.log_softmax(scaled_logits, dim=1)
            loss = nll_criterion(log_probs, valid_labels)
            loss.backward()
            return loss

        optimizer.step(eval)

        after_temperature_nll = nll_criterion(
            torch.log_softmax(self.temperature_scale(valid_logits, temperature), dim=1),
            valid_labels
        ).item()

        print('Optimal temperature: %.3f' % temperature.item())
        print('After temperature - NLL: %.3f' % after_temperature_nll)

        return temperature.item(), before_temperature_nll, after_temperature_nll