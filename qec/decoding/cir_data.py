from args import args
import torch
import time
import sys
from torch.optim.lr_scheduler import StepLR
from os.path import abspath, dirname, exists
sys.path.append(abspath(dirname(__file__)).strip('decoding'))
from module import MADE, Data, mod2

basis, d, r = 'X', 5, 5
center = '5_5'

path_s = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/detection_events.b8'
path_l = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/obs_flips_actual.01'
path_dem = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/pij_from_even_for_odd.dem'
data = Data(d, r, path_s, path_l)


syndromes = torch.tensor(data.syndromes())*1.
logicals = torch.tensor(data.logical_flip())*1.
logicals_pre_TN = torch.tensor(data.logical_flip(path = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/obs_flips_predicted_by_tensor_network_contraction.01'))*1.
logicals_pre_MWPM =  torch.tensor(data.logical_flip(path = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/obs_flips_predicted_by_pymatching.01'))*1.
logicals_pre_BM =  torch.tensor(data.logical_flip(path = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/obs_flips_predicted_by_belief_matching.01'))*1.
logicals_pre_CM =  torch.tensor(data.logical_flip(path = abspath(dirname(__file__)).strip('decoding') + 'google_data/surface_code_b'+basis+'_d{}_r0{}_center_'.format(d, r)+center+'/obs_flips_predicted_by_correlated_matching.01'))*1.



n_input = syndromes.size(0)
input = torch.hstack((syndromes, logicals))
data = torch.vstack([input]*10)
training_size = n_input*9
test_size = n_input*1

rand = torch.randperm(n_input*10)
data = data[rand]
training_set = data[:training_size]
test_set = data[training_size:]

print(training_size, test_size)



def forward(n_s, m, van, syndrome, device, dtype, k=1):
    condition = syndrome*2-1
    x = (van.partial_forward(n_s=n_s, condition=condition, device=device, dtype=dtype, k=k) + 1)/2
    x = x[:, m:m+int(2*k)]
    return x

if __name__ == '__main__':
    from module import Surfacecode
    with open(path_dem, 'r') as file:
        dem = file.read()
    # print(dem)
    import stim
    dem = stim.DetectorErrorModel.from_file(path_dem)
    sampler = dem.compile_sampler()
    # samples = sampler.sample(2)
    # s = torch.hstack((torch.tensor(samples[0])*1.0, torch.tensor(samples[1])*1.0))
    # print(s.shape)

    ni = input.size(1)
    epoch = 10000
    batch = 10000
    
    lr = 0.001

    ltn = abs(logicals-logicals_pre_TN).sum()/test_size
    lmw = abs(logicals-logicals_pre_MWPM).sum()/test_size
    lbm = abs(logicals-logicals_pre_BM).sum()/test_size
    lcm = abs(logicals-logicals_pre_CM).sum()/test_size

    print(ltn, lmw, lbm, lcm)

    device='cuda:0'
    dtype = torch.float32
    
    training_set = training_set.to(device).to(dtype)
    test_set = test_set.to(device).to(dtype)


    

    van = MADE(n=ni, depth=3, width=15, residual=False).to(device).to(dtype)

    optimizer = torch.optim.Adam(van.parameters(), lr=lr)#, momentum=0.9)
    scheduler = StepLR(optimizer, step_size=500, gamma=0.9)
    # loss_his = []
    # lo_his = []
    for l in range(epoch):
        
        a = torch.randint(0, int(training_size/batch), (1,))
        s = (training_set[a*batch:(a+1)*batch])*2-1
        logp = van.log_prob(s)#a*batch:(a+1)*batch
        # samples = sampler.sample(batch)
        # s = torch.hstack((torch.tensor(samples[0])*1.0, torch.tensor(samples[1])*1.0)).to(device).to(dtype)
        # logp = van.log_prob((s*2-1))
    
        loss = torch.mean((-logp), dim=0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if optimizer.state_dict()['param_groups'][0]['lr'] > 0.0002 :
            scheduler.step()
        
        if (l) % 1000 == 0:
            lconf = forward(n_s=test_size, m=ni-1, van=van, syndrome=test_set[:, :-1], device=device, dtype=dtype, k=1/2)
            
            logical_error_rate = abs(test_set[:, -1]-lconf.squeeze()).sum()/test_size
            
            print(logical_error_rate)

    # torch.save(van, abspath(dirname(__file__))+'/net/cir/d{}_r{}.pt'.format(d, r))
