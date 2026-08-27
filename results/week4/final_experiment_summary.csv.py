experiment,model,imgsz,targeted_augmentation,optimizer,val_mAP50,val_mAP50_95,test_mAP50,test_mAP50_95,decision
Baseline,YOLOv8n,640,None,Default,0.625,0.398,,,Baseline
Larger Model,YOLOv8s,640,None,Default,0.698,0.437,,,Improved
High Resolution,YOLOv8n,960,None,Default,0.348,0.219,,,Rejected
Other Augmentation x2,YOLOv8s,640,other_object x2,Default,0.713,0.428,,,Rejected due to class imbalance
Other Augmentation x1,YOLOv8s,640,other_object x1,Default,0.717,0.450,0.748,0.525,Final Model
CosLR Optimization,YOLOv8s,640,other_object x1,AdamW + CosLR,0.762,0.484,0.581,0.389,Rejected due to poor test generalization
TTA,YOLOv8s,640,other_object x1,Default + TTA,0.671,0.413,,,Rejected