"""Starter IPO training entrypoint for the class project.

This script wires model loading, data loading, and optimizer setup.
Students are expected to implement `train(...)` for the IPO objective.
"""

import sys
from pathlib import Path

# Allow `python ipo_trainer/ipo.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from ipo_trainer.ipo_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
import copy
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device, use_gradient_checkpointing=True):
    """Load trainable policy model and frozen reference model."""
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

    # IPO compares policy preferences to a fixed baseline policy.
    reference_model = copy.deepcopy(model)
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model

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
    reference_model,
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0,
    beta=0.1,
    average_logps=False,
    loss_type='ipo',
    test_every_global_step=12,
):
    # TODO(student): implement IPO-style pairwise optimization.
    # Expected high-level flow:
    # 1) Compute policy log-probs for chosen/rejected responses.
    # 2) Compute frozen-reference log-probs for chosen/rejected responses.
    # 3) Build the pairwise objective (IPO or related variant).
    # 4) Apply gradient accumulation, clipping, logging, and checkpointing.
    assert loss_type == 'ipo'
    print("Starting training loop...")
    print(f"test_every_global_step: {test_every_global_step}, gradient_accumulation_steps: {gradient_accumulation_steps}, device: {device}")
    model = model.to(device)
    reference_model = reference_model.to(device)
    optimizer.zero_grad()

    def get_log_prob_ratio(input_ids, attention_mask, is_response_token) -> torch.Tensor:
        B, L = input_ids.shape
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        ref_outputs = reference_model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        ref_logits = ref_outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        mask = ((is_response_token[:, 1:] == 1) & (attention_mask[:, 1:] == 1))
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        log_probs_for_labels = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        assert log_probs_for_labels.shape == (B, L-1) 
        ref_log_probs_for_labels = ref_log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        assert ref_log_probs_for_labels.shape == (B, L-1) 
        log_probs_for_labels = (log_probs_for_labels * mask).sum(dim=1)
        ref_log_probs_for_labels = (ref_log_probs_for_labels * mask).sum(dim=1)
        assert log_probs_for_labels.shape == (B,)
        assert ref_log_probs_for_labels.shape == (B,)
        return log_probs_for_labels - ref_log_probs_for_labels 

    def batch_metrics(batch):
        input_ids_w = batch['input_ids_w']
        attention_mask_w = batch['attention_mask_w']
        is_response_token_w = batch['is_response_token_w']
        input_ids_l = batch['input_ids_l']
        attention_mask_l = batch['attention_mask_l']
        is_response_token_l = batch['is_response_token_l']
        log_prob_ratio_w = get_log_prob_ratio(input_ids_w, attention_mask_w, is_response_token_w)
        log_prob_ratio_l = get_log_prob_ratio(input_ids_l, attention_mask_l, is_response_token_l)
        log_prob_ratio_diff = log_prob_ratio_w - log_prob_ratio_l
        loss = (log_prob_ratio_diff - 0.5/beta) ** 2
        return loss.mean(), log_prob_ratio_diff.mean()

    global_step = 0
    step = 0

    for epoch in range(num_epochs):
        for step_in_epoch, batch in enumerate(tqdm.tqdm(train_dataloader, desc=f"Train: epoch {epoch+1}/{num_epochs}")):
            # print(f"Step: {step}")
            batch = {k: v.to(device) for k, v in batch.items()}            
            loss, log_prob_ratio_diff = batch_metrics(batch)
            (loss / gradient_accumulation_steps).backward()

            last_step = (step_in_epoch == len(train_dataloader) - 1 and epoch == num_epochs - 1)
            is_update_step = ((step + 1) % gradient_accumulation_steps == 0 or last_step)
            if is_update_step:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                wandb.log({
                    'train_loss': loss.item(),
                    'train_log_prob_ratio_diff': log_prob_ratio_diff.item(),
                    'train_reward_diff': log_prob_ratio_diff.item() * beta,
                    'epoch': epoch + (step_in_epoch+1) / len(train_dataloader)
                }, step=global_step)
                print(f'Global step: {global_step}')

                do_test = ((global_step+1) % test_every_global_step == 0 or last_step)
                if do_test:
                    print("Evaluating on test set ...")
                    model.eval()
                    acc_test_loss = 0.0
                    acc_test_log_prob_ratio_diff = 0.0
                    with torch.no_grad():
                        for test_batch in tqdm.tqdm(test_dataloader, desc="Evaluating on test set"):
                            test_batch = {k: v.to(device) for k, v in test_batch.items()}
                            loss, log_prob_ratio_diff = batch_metrics(test_batch)
                            acc_test_loss += loss.item()
                            acc_test_log_prob_ratio_diff += log_prob_ratio_diff.item()

                    avg_test_loss = acc_test_loss / len(test_dataloader)
                    avg_test_log_prob_ratio_diff = acc_test_log_prob_ratio_diff / len(test_dataloader)
                    wandb.log({
                        'test_loss': avg_test_loss,
                        'test_log_prob_ratio_diff': avg_test_log_prob_ratio_diff,
                        'test_reward_diff': avg_test_log_prob_ratio_diff * beta,
                    }, step=global_step)
                    print(f"Global step: {global_step}, Test loss: {avg_test_loss:.4f}, Test log-prob ratio diff: {avg_test_log_prob_ratio_diff:.4f}")
                    model.train()

                global_step += 1
            step += 1

    if save_model:
        save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            output_dir=output_dir
        )
    
    print("End training loop.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='asingh15/countdown_tasks_3to4-dpo')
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
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--average_logps', type=int, default=0)
    parser.add_argument('--loss_type', type=str, default='dpo')
    parser.add_argument('--test_every_global_step', type=int, default=20)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer, reference_model = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name, 
        tokenizer=tokenizer, 
        max_prompt_length=args.max_prompt_length, 
        max_response_length=args.max_response_length, 
        batch_size=args.batch_size, 
        splits=['train', 'test'],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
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
        reference_model,
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping,
        args.beta,
        args.average_logps,
        args.loss_type,
        args.test_every_global_step,
    )

if __name__ == "__main__":
    main()
