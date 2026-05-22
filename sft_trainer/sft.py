"""Starter SFT training entrypoint for the class project.

This file is intentionally incomplete. Students are expected to implement
`train(...)` while reusing the data/model setup provided here.
"""

import sys
from pathlib import Path

# Allow `python sft_trainer/sft.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from sft_trainer.sft_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device='cuda', use_gradient_checkpointing=True):
    """Load policy model + tokenizer for SFT training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")
    
    model.train()
    return model, tokenizer

def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()

def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save({
        'scheduler': scheduler.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, os.path.join(output_dir, 'train_states.pth'))
    print(f"Train_states saved to {output_dir}")

def train(
    model, 
    tokenizer, 
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0
):
    # DONE(student): implement the SFT optimization loop.
    # Expected high-level flow:
    # 1) Forward pass on `input_ids` and compute token-level log-probs.
    # 2) Mask loss to response tokens only using `is_response_token`.
    # 3) Backprop, optionally clip gradients, then optimizer/scheduler steps.
    # 4) Periodically evaluate on `test_dataloader` and log metrics to W&B.
    # 5) Save checkpoints under `output_dir` when requested.
    print("Starting training loop...")
    model = model.to(device)
    optimizer.zero_grad()

    def batch_metrics(batch):
        outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
        logits = outputs.logits[:, :-1, :]
        labels = batch['input_ids'][:, 1:]
        mask = (batch['is_response_token'][:, 1:] == 1) & (batch['attention_mask'][:, 1:] == 1)

        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        token_count = mask.sum().clamp_min(1)
        loss = -(token_log_probs * mask).sum() / token_count

        predictions = logits.argmax(dim=-1)
        accuracy = ((predictions == labels) & mask).sum().float() / token_count
        return loss, accuracy

    global_step = 0
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        model.train()
        train_loss_total = 0.0
        train_acc_total = 0.0
        for step, batch in enumerate(tqdm.tqdm(train_dataloader)):
            batch = {k: v.to(device) for k, v in batch.items()}

            loss, accuracy = batch_metrics(batch)
            (loss / gradient_accumulation_steps).backward()
            train_loss_total += loss.item()
            train_acc_total += accuracy.item()

            is_update_step = (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_dataloader)
            if is_update_step:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                wandb.log({
                    "train/loss": loss.item(),
                    "train/token_accuracy": accuracy.item(),
                    "train/learning_rate": scheduler.get_last_lr()[0],
                    "epoch": epoch + (step + 1) / len(train_dataloader),
                }, step=global_step)
                global_step += 1

        avg_train_loss = train_loss_total / len(train_dataloader)
        avg_train_acc = train_acc_total / len(train_dataloader)

        model.eval()
        test_loss_total = 0.0
        test_acc_total = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(test_dataloader, desc="Evaluating"):
                batch = {k: v.to(device) for k, v in batch.items()}
                loss, accuracy = batch_metrics(batch)
                test_loss_total += loss.item()
                test_acc_total += accuracy.item()

        avg_test_loss = test_loss_total / len(test_dataloader)
        avg_test_acc = test_acc_total / len(test_dataloader)
        print(
            f"Train loss: {avg_train_loss:.4f}, train token accuracy: {avg_train_acc:.4f}, "
            f"test loss: {avg_test_loss:.4f}, test token accuracy: {avg_test_acc:.4f}"
        )
        wandb.log({
            # "epoch/train_loss": avg_train_loss,
            # "epoch/train_token_accuracy": avg_train_acc,
            "epoch/test_loss": avg_test_loss,
            "epoch/test_token_accuracy": avg_test_acc,
        }, step=global_step)

        # if save_model:
        #     save_checkpoint(
        #         model=model,
        #         tokenizer=tokenizer,
        #         optimizer=optimizer,
        #         scheduler=scheduler,
        #         output_dir=os.path.join(output_dir, f"epoch_{epoch + 1}")
        #     )

    if save_model:
        save_checkpoint(model=model, tokenizer=tokenizer, optimizer=optimizer, scheduler=scheduler, output_dir=output_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='Asap7772/cog_behav_all_strategies')
    parser.add_argument('--output_dir', type=str, default='sft_model')
    parser.add_argument('--max_prompt_length', type=int, default=512)
    parser.add_argument('--max_response_length', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--wandb_project', type=str, default='sft_default_project')
    parser.add_argument('--wandb_name', type=str, default='test')
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--gradient_checkpointing', type=int, default=1)
    parser.add_argument('--gradient_clipping', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name, 
        tokenizer=tokenizer, 
        max_prompt_length=args.max_prompt_length, 
        max_response_length=args.max_response_length, 
        batch_size=args.batch_size, 
        splits=['train', 'test'],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
    )
    train_dataloader, test_dataloader = dataloaders['train'], dataloaders['test']
    # Scheduler steps happen only after an optimizer step, so account for
    # gradient accumulation when estimating total training steps.
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model, 
        tokenizer, 
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping
    )

if __name__ == "__main__":
    main()
