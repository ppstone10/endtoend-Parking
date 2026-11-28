"""Read-only trajectory-conditioned sampling of the current sensor BEV."""
import numpy as np
import torch
from torch.nn import functional as F


def native_sample_indices(length):
    if length < 1:
        raise ValueError('empty neural reference')
    prefix = np.minimum(np.arange(16),length-1)
    tail = np.linspace(min(16,length-1),length-1,16).astype(np.int64)
    return np.concatenate((prefix,tail))


def world_to_ego(points,state):
    points = np.asarray(points,dtype=np.float32)
    state = np.asarray(state,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=3 or state.shape[0]<3:
        raise ValueError('invalid world path or state')
    delta = points[:,:2]-state[None,:2]
    c,s = np.cos(state[2]),np.sin(state[2])
    return np.column_stack((delta[:,0]*c+delta[:,1]*s,-delta[:,0]*s+delta[:,1]*c,
        np.arctan2(np.sin(points[:,2]-state[2]),np.cos(points[:,2]-state[2])))).astype(np.float32)


def sample_current_bev(data,extent,local_poses,length,width):
    data = torch.as_tensor(np.asarray(data,dtype=np.float32))
    poses = torch.as_tensor(local_poses,dtype=torch.float32)
    if data.ndim!=3 or data.shape[0]!=5 or poses.ndim!=2 or poses.shape[1]!=3:
        raise ValueError('invalid BEV or pose schema')
    if not bool(torch.isfinite(data).all() and torch.isfinite(poses).all()):
        raise ValueError('nonfinite score observation')
    front,back,left,right = map(float,extent)
    if min(front,back,left,right,length,width)<=0:
        raise ValueError('invalid observation or vehicle extent')
    offsets = torch.tensor([[0,0],[length/2,width/2],[length/2,-width/2],[-length/2,width/2],
        [-length/2,-width/2],[length/2,0],[-length/2,0],[0,width/2],[0,-width/2]],dtype=torch.float32)
    c,s = poses[:,2:3].cos(),poses[:,2:3].sin()
    x = poses[:,0:1]+c*offsets[None,:,0]-s*offsets[None,:,1]
    y = poses[:,1:2]+s*offsets[None,:,0]+c*offsets[None,:,1]
    grid = torch.stack((2*(y+right)/(left+right)-1,2*(front-x)/(front+back)-1),dim=-1)[None]
    observed = torch.cat((data,torch.ones_like(data[:1])),dim=0)[None]
    samples = F.grid_sample(observed,grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0]
    # six channels (including visibility) x nine footprint points, ordered identically online/offline.
    return samples.permute(1,0,2).reshape(len(poses),54).numpy()


def candidate_sequence(points,dt,state,goal,bev,extent,length,width):
    if not np.isfinite(dt) or dt<=0:
        raise ValueError('invalid native reference dt')
    local = world_to_ego(points,state)
    indices = native_sample_indices(len(local))
    selected = local[indices]
    local_goal = world_to_ego(np.asarray(goal,dtype=np.float32)[None],state)[0]
    geometry = np.column_stack((selected[:,:2]/20,np.sin(selected[:,2]),np.cos(selected[:,2]),
        indices*dt/64,np.linspace(0,1,32),(local_goal[None,:2]-selected[:,:2])/20)).astype(np.float32)
    sampled = sample_current_bev(bev,extent,selected,length,width)
    result = np.concatenate((geometry,sampled),axis=1).T.copy()
    if result.shape!=(62,32) or not np.isfinite(result).all():
        raise ValueError('nonfinite or invalid candidate sequence')
    return torch.from_numpy(result)
