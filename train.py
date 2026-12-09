#!/usr/bin/env python3
"""Train/evaluate a reconstruction on a NEW reproducible manifest split.

This is NOT a replay of the unavailable historical training run or its test set.
Examples in README.md; output predictions are computed from real model inference.
"""
from __future__ import annotations
import argparse, csv, json, os, random, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import CLASSES, make_model
from evaluate import metrics


def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


class ManifestDataset(Dataset):
    def __init__(self, rows, data_dir, train, image_size):
        self.rows=list(rows)
        self.data_dir=Path(data_dir).resolve()
        self.transform = transforms.Compose([
            transforms.Resize((image_size,image_size)),
            *( [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                transforms.RandomRotation(40), transforms.ColorJitter(contrast=0.2),
                transforms.RandomAffine(0,scale=(0.9,1.1)),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1,0.5))]
              if train else [] ),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225)),
        ])
    def __len__(self): return len(self.rows)
    def __getitem__(self,idx):
        row=self.rows[idx]
        path=(self.data_dir/row['relative_path']).resolve()
        if not path.is_relative_to(self.data_dir):raise ValueError('Manifest path escapes dataset root')
        with Image.open(path) as im: x=self.transform(im.convert('RGB'))
        return x,CLASSES.index(row['class']),row['relative_path']


def run_epoch(model, loader, device, optimizer, criterion):
    training = optimizer is not None
    model.train(training)
    total=0;correct=0;loss_sum=0.
    for images,labels,_ in loader:
        images=images.to(device);labels=labels.to(device)
        with torch.set_grad_enabled(training):
            logits=model(images)
            loss=criterion(logits,labels)
            if training:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        total+=labels.numel();correct+=(logits.argmax(1)==labels).sum().item();loss_sum+=loss.item()*labels.numel()
    return {'loss':loss_sum/max(1,total),'accuracy':correct/max(1,total)}


def predict_rows(model, loader, device):
    model.eval();outputs=[]
    with torch.no_grad():
        for images,labels,paths in loader:
            logits=model(images.to(device))
            prob=torch.softmax(logits,dim=1).cpu().numpy()
            for i,path in enumerate(paths):
                row={'relative_path':path,'true_class':CLASSES[int(labels[i])],
                     'predicted_class':CLASSES[int(prob[i].argmax())]}
                row.update({'p_'+name:float(prob[i,k]) for k,name in enumerate(CLASSES)})
                outputs.append(row)
    return outputs


def save_csv(path,rows):
    if not rows:raise ValueError('Empty predictions')
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--data',required=True)
    p.add_argument('--out',default='outputs/model_run')
    p.add_argument('--model',default='DeepGeoFormer++',help='Name from models.py')
    p.add_argument('--fusion',choices=['attention','se','concat','probability_average'],default='attention')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--image-size',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--freeze-epochs',type=int,default=10)
    p.add_argument('--deterministic',action='store_true')
    p.add_argument('--no-pretrained',action='store_true',help='Smoke tests only; deviates from manuscript')
    args=p.parse_args()
    output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    with Path(args.manifest).open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    for row in rows:
        if row['class'] not in CLASSES or row.get('split') not in ('train','val','test'):
            raise ValueError('Invalid manifest row')
    set_seed(args.seed,args.deterministic)
    data={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    if any(not x for x in data.values()):raise ValueError('All three splits must be nonempty')
    loaders={s:DataLoader(ManifestDataset(data[s],args.data,s=='train',args.image_size),
            batch_size=args.batch_size,shuffle=(s=='train'),num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available()) for s in data}
    model,details=make_model(args.model,args.image_size,not args.no_pretrained,args.fusion)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=model.to(device)
    loss_fn=nn.NLLLoss() if args.model=='DeepGeoFormer++' and args.fusion=='probability_average' else nn.CrossEntropyLoss()
    history=[];best=float('inf');best_path=output/'best_model.pt'
    for ep in range(1,args.epochs+1):
        frozen=ep<=args.freeze_epochs
        if args.model=='DeepGeoFormer++':model.freeze_backbones(frozen)
        elif ep==1 or ep==args.freeze_epochs+1:
            for param in model.parameters():param.requires_grad=True
            if frozen:
                for name,param in model.named_parameters():
                    if 'head' not in name and 'classifier' not in name and 'fc.' not in name:
                        param.requires_grad=False
        if ep==1 or ep==args.freeze_epochs+1:
            active=[param for param in model.parameters() if param.requires_grad]
            lr=1e-3 if frozen else 1e-4
            if args.model=='DeepGeoFormer++':optimizer=torch.optim.NAdam(active,lr=lr)
            else:optimizer=torch.optim.AdamW(active,lr=lr,weight_decay=0.01)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=0.5,patience=2)
        train=run_epoch(model,loaders['train'],device,optimizer,loss_fn)
        val=run_epoch(model,loaders['val'],device,None,loss_fn)
        scheduler.step(val['loss'])
        history.append({'epoch':ep,'train':train,'validation':val,'lr':optimizer.param_groups[0]['lr']})
        print(f"Epoch {ep}/{args.epochs}: train={train['accuracy']:.4f}, val={val['accuracy']:.4f}",flush=True)
        if val['loss']<best:
            best=val['loss'];torch.save({'state_dict':model.state_dict(),'details':details,'seed':args.seed},best_path)
    checkpoint=torch.load(best_path,map_location=device,weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    preds=predict_rows(model,loaders['test'],device)
    save_csv(output/'test_predictions.csv',preds)
    result=metrics(preds)
    provenance={'source':'NEW reconstruction, not historical code', 'manifest':str(Path(args.manifest).resolve()),
        'seed':args.seed,'seed_provenance':'newly selected by this reference implementation',
        'model':details,'device':str(device),'torch_version':torch.__version__,
        'pretrained':not args.no_pretrained,'data_transforms':'torchvision; blur as a noise-like augmentation proxy; exact original augmentation unavailable',
        'optimizer':'NAdam' if args.model=='DeepGeoFormer++' else 'AdamW',
        'schedule':'frozen first, unfrozen second, 20 epochs by default',
        'history':history,'test_metrics':result}
    (output/'run_provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
