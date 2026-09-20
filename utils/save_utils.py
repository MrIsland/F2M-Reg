import os, sys, re
import cv2
import torch
from glob import glob
import numpy as np
from utils.common import matrix_to_quaternion

def sort_key(s):
    tail = s.split('/')[-1]
    c = re.findall('\\d+', tail)[0]
    return int(c)

def save_poses_list(path, poses, type='matrix'):
    if not os.path.exists(path):
        os.makedirs(path)
    for i in range(len(poses)):
        file = open(os.path.join(path, '{}.txt').format(i), 'w')
        pose = poses[i].detach().cpu().numpy()
        for p in range(4):
            sstr = str(pose[p][0]) + ' ' + str(pose[p][1]) + ' ' + str(pose[p][2]) + ' ' + str(pose[p][3]) + '\n'
            file.write(sstr)
        file.close()

def save_poses_range(path, poses, begin, end, type='matrix'):
    if not os.path.exists(path):
        os.makedirs(path)
    for i in range(begin, end + 1):
        file = open(os.path.join(path, '{}.txt').format(i), 'w')
        pose = poses[i].detach().cpu().numpy()
        for p in range(4):
            sstr = str(pose[p][0]) + ' ' + str(pose[p][1]) + ' ' + str(pose[p][2]) + ' ' + str(pose[p][3]) + '\n'
            file.write(sstr)
        file.close()

def save_poses(path, poses, type='matrix'):
    if not os.path.exists(path):
        os.makedirs(path)
    poses = poses.detach().cpu().numpy()
    for i in range(poses.shape[0]):
        file = open(os.path.join(path, '{}.txt').format(i), 'w')
        for p in range(4):
            sstr = str(poses[i][p][0]) + ' ' + str(poses[i][p][1]) + ' ' + str(poses[i][p][2]) + ' ' + str(poses[i][p][3]) + '\n'
            file.write(sstr)
        file.close()

def read_4x4_matrix_from_file(txt):
    file = open(txt, 'r')
    res = []
    read_in = file.read().split('\n')
    for i in range(4):
        read_in_line = read_in[i].split('\t')
        p_line = np.array([float(read_in_line[0]), float(read_in_line[1]), float(read_in_line[2]), float(read_in_line[3])])
        res.append(p_line)
    res = np.array(res)
    file.close()
    return res

def save_poses_from_matrix_to_tum(pathin, pathout):
    file_txt = sorted(glob('{}/*.txt'.format(pathin)), key=sort_key)
    file_out = open(pathout, 'w')
    for i, txt in enumerate(file_txt):
        matrix = read_4x4_matrix_from_file(txt)
        qua = matrix_to_quaternion(torch.FloatTensor(matrix[:3, :3]))
        out_str = str(float(i))
        for p in range(3):
            out_str += ' ' + str(matrix[:, 3][p])
        for p in range(qua.shape[0]):
            out_str += ' ' + str(np.array(qua[p]))
        out_str += '\n'
        file_out.write(out_str)
    file_out.close()
