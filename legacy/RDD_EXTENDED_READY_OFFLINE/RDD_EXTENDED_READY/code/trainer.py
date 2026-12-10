from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from eca import attach,ECAWrapper
class ECATrainer(DetectionTrainer):
 def get_model(self,cfg=None,weights=None,verbose=True):
  model=DetectionModel(cfg,nc=self.data['nc'],ch=self.data.get('channels',3),verbose=verbose)
  # On resume, reconstruct the wrapper before loading its state dict.
  wm=weights.get('model') if isinstance(weights,dict) else weights
  wrapped=wm is not None and any(isinstance(x,ECAWrapper) for x in wm.modules())
  if wrapped:attach(model)
  if weights is not None:model.load(weights)
  if not wrapped:attach(model)
  return model
