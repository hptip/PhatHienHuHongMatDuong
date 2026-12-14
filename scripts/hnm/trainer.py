"""Candidate Ultralytics integration; requires GPU smoke acceptance before main runs."""
import os,json
from pathlib import Path
from torch.utils.data import Sampler
from ultralytics.models.yolo.detect import DetectionTrainer

class EpochSampler(Sampler):
    def __init__(self, dataset, root, arm):
        self.root=Path(root)
        self.arm=arm
        self.epoch=0
        self.ids={}
        for i,p in enumerate(dataset.im_files):
            sha=Path(p).stem.split("_")[-1]
            if sha in self.ids: raise RuntimeError("Duplicate dataset ID")
            self.ids[sha]=i
        self.n=len(dataset)
    def set_epoch(self,epoch):
        self.epoch=int(epoch)
    def __len__(self): return self.n
    def __iter__(self):
        path=self.root/"mining/schedules"/f"{self.arm}_{self.epoch:03d}.txt"
        ids=path.read_text().splitlines()
        if len(ids)!=self.n: raise RuntimeError("Schedule length mismatch")
        return iter([self.ids[x] for x in ids])

class HNMTrainer(DetectionTrainer):
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode="train"):
        if mode!="train":
            return super().get_dataloader(dataset_path,batch_size,rank,mode)
        if rank not in (-1,0) or self.args.workers!=0 or self.args.rect:
            raise RuntimeError("HNM requires single GPU, workers=0, rect=False")
        from torch.utils.data import DataLoader
        dataset=self.build_dataset(dataset_path,mode,batch_size)
        sampler=EpochSampler(dataset,os.environ["HNM_ROOT"],os.environ["HNM_ARM"])
        class Loader(DataLoader):
            def reset(self): pass
        loader=Loader(dataset,batch_size=batch_size,sampler=sampler,num_workers=0,
                      collate_fn=dataset.collate_fn,pin_memory=True,drop_last=False)
        def set_epoch(trainer):
            sampler.set_epoch(trainer.epoch)
        self.add_callback("on_train_epoch_start",set_epoch)
        return loader
