"""CIFAR-10 training and fixed-order export for the Rank evaluation."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
import random
import argparse
import time
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import datasets, transforms, models

ROOT = Path(__file__).resolve().parent
MEAN, STD = (.4914,.4822,.4465), (.2470,.2435,.2616)

def network(name):
    if name == 'resnet18':
        m = models.resnet18(weights=None, num_classes=10)
        m.conv1 = nn.Conv2d(3,64,3,padding=1,bias=False)
        nn.init.kaiming_normal_(m.conv1.weight, mode='fan_out', nonlinearity='relu')
        m.maxpool = nn.Identity()
    else:
        m = models.mobilenet_v3_small(weights=None,num_classes=10)
        m.features[0][0].stride = (1,1)
    return m

def run(model, seed, train, test, smoke):
    out = ROOT / ('smoke_outputs' if smoke else 'outputs')
    out.mkdir(exist_ok=True)
    dest = out / f'{model}_{seed}.npz'
    epochs = 1 if smoke else 60
    if dest.exists() and not smoke:
        with np.load(dest,allow_pickle=False) as z:
            assert z['probs'].shape == (10000,10)
            assert np.array_equal(z['labels'], test.targets)
            assert np.isfinite(z['probs']).all()
        print('Existing export, skipping',dest)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = network(model).cuda()
    batches = DataLoader(Subset(train,range(512)) if smoke else train,
        batch_size=64,shuffle=True,num_workers=0,pin_memory=True,
        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=.0005,nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    meta = dict(test_batch_size=64,batch_size=batches.batch_size,model=model,seed=seed,epochs=epochs,smoke=smoke,torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),device=torch.cuda.get_device_name(),train_loss=[])
    start=time.monotonic()
    for epoch in range(epochs):
        net.train()
        loss_sum=torch.zeros((),device='cuda')
        for x,y in batches:
            x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                loss=nn.functional.cross_entropy(net(x),y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum+=loss.detach()*len(y)
        sched.step()
        mean_loss=loss_sum.item()/len(batches.dataset)
        if not np.isfinite(mean_loss):
            raise ValueError('Nonfinite training loss')
        meta['train_loss'].append(mean_loss)
        print(model,seed,epoch+1,epochs,f'loss={mean_loss:.4f}',flush=True)
    net.eval()
    scores=[]
    labels=[]
    with torch.inference_mode():
        for x,y in DataLoader(test,batch_size=64,shuffle=False,num_workers=0):
            scores.append(net(x.cuda()).softmax(1).cpu().numpy())
            labels.append(y.numpy())
    p=np.concatenate(scores)
    y=np.concatenate(labels)
    assert p.shape==(10000,10) and np.isfinite(p).all()
    assert np.allclose(p.sum(1),1,atol=1e-5) and (p>=0).all()
    assert np.array_equal(y,test.targets)
    meta.update(seconds=time.monotonic()-start,accuracy=float((p.argmax(1)==y).mean()))
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,probs=p,labels=y)
    tmp.replace(dest)
    print('Saved',dest,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA not available. Check NVIDIA driver and CUDA-enabled PyTorch installation.')
    data=ROOT/'data'
    base=[transforms.ToTensor(),transforms.Normalize(MEAN,STD)]
    train=datasets.CIFAR10(data,train=True,download=True,
        transform=transforms.Compose([transforms.RandomCrop(32,padding=4),
        transforms.RandomHorizontalFlip(),*base]))
    test=datasets.CIFAR10(data,train=False,download=False,transform=transforms.Compose(base))
    for seed in ([17] if args.mode=='smoke' else [17,29,43]):
        for model in ['resnet18','mobilenet_v3_small']:
            run(model,seed,train,test,args.mode=='smoke')

if __name__=='__main__':
    main()
