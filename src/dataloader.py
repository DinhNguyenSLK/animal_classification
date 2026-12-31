from torch.utils.data import DataLoader

def dataloader(dataset, set_name, num_workers=1, batch_size=32):
    if set_name == 'train':
        return DataLoader(dataset,
                          batch_size=batch_size,
                          shuffle=True, 
                          num_workers=num_workers) # using pin_memory to increase speed copy from cpu to gpu
    
    elif set_name in ['test', 'valid']:
        return DataLoader(dataset,
                          batch_size=batch_size, 
                          shuffle=False, 
                          num_workers=num_workers)
    else:
        raise ValueError('Invalid set name')
