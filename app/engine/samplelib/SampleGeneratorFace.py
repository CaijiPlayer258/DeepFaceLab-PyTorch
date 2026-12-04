import multiprocessing
import time
import traceback
import os

import cv2
import numpy as np

from core import mplib
from core.interact import interact as io
from core.joblib import SubprocessGenerator, ThisThreadGenerator
from facelib import LandmarksProcessor
from samplelib import (SampleGeneratorBase, SampleLoader, SampleProcessor,
                       SampleType)


'''
arg
output_sample_types = [
                        [SampleProcessor.TypeFlags, size, (optional) {} opts ] ,
                        ...
                      ]
'''
class SampleGeneratorFace(SampleGeneratorBase):
    def __init__ (self, samples_path, debug=False, batch_size=1,
                        random_ct_samples_path=None,
                        sample_process_options=SampleProcessor.Options(),
                        output_sample_types=[],
                        uniform_yaw_distribution=False,
                        generators_count=4,
                        raise_on_no_data=True,                        
                        **kwargs):

        super().__init__(debug, batch_size)
        self.initialized = False
        self.sample_process_options = sample_process_options
        self.output_sample_types = output_sample_types
        
        if self.debug:
            self.generators_count = 1
        else:
            self.generators_count = max(1, generators_count)

        samples = SampleLoader.load (SampleType.FACE, samples_path)
        self.samples_len = len(samples)
        
        if self.samples_len == 0:
            if raise_on_no_data:
                raise ValueError('No training data provided.')
            else:
                return
                
        rnd_seed = kwargs.get('rnd_seed', None)
        if rnd_seed is None:
            seed_env = os.environ.get('DFL_INDEX_SEED', None)
            if seed_env is not None and str(seed_env).strip() != '':
                try:
                    rnd_seed = int(seed_env)
                except Exception:
                    rnd_seed = None

        if uniform_yaw_distribution:
            samples_pyr = [ ( idx, sample.get_pitch_yaw_roll() ) for idx, sample in enumerate(samples) ]
            
            grads = 128
            #instead of math.pi / 2, using -1.2,+1.2 because actually maximum yaw for 2DFAN landmarks are -1.2+1.2
            grads_space = np.linspace (-1.2, 1.2,grads)

            yaws_sample_list = [None]*grads
            for g in io.progress_bar_generator ( range(grads), "Sort by yaw"):
                yaw = grads_space[g]
                next_yaw = grads_space[g+1] if g < grads-1 else yaw

                yaw_samples = []
                for idx, pyr in samples_pyr:
                    s_yaw = -pyr[1]
                    if (g == 0          and s_yaw < next_yaw) or \
                    (g < grads-1     and s_yaw >= yaw and s_yaw < next_yaw) or \
                    (g == grads-1    and s_yaw >= yaw):
                        yaw_samples += [ idx ]
                if len(yaw_samples) > 0:
                    yaws_sample_list[g] = yaw_samples
            
            yaws_sample_list = [ y for y in yaws_sample_list if y is not None ]
            
            # Index2DHost 当前不支持 rnd_seed；该路径仍保持原行为。
            index_host = mplib.Index2DHost( yaws_sample_list )
        else:
            index_host = mplib.IndexHost(self.samples_len, rnd_seed=rnd_seed)

        if random_ct_samples_path is not None:
            ct_samples = SampleLoader.load (SampleType.FACE, random_ct_samples_path)
            ct_index_host = mplib.IndexHost( len(ct_samples), rnd_seed=rnd_seed )
        else:
            ct_samples = None
            ct_index_host = None

        if self.debug:
            self.generators = [ThisThreadGenerator ( self.batch_func, (samples, index_host.create_cli(), ct_samples, ct_index_host.create_cli() if ct_index_host is not None else None) )]
        else:
            self.generators = [SubprocessGenerator ( self.batch_func, (samples, index_host.create_cli(), ct_samples, ct_index_host.create_cli() if ct_index_host is not None else None), start_now=False ) \
                               for i in range(self.generators_count) ]
                               
            SubprocessGenerator.start_in_parallel( self.generators )

        self.generator_counter = -1
        
        self.initialized = True

    def close(self):
        gens = getattr(self, 'generators', None)
        if not gens:
            return
        for g in gens:
            try:
                if hasattr(g, 'close'):
                    g.close()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
        
    #overridable
    def is_initialized(self):
        return self.initialized
        
    def __iter__(self):
        return self

    def __next__(self):
        if not self.initialized:
            return []
            
        self.generator_counter += 1
        generator = self.generators[self.generator_counter % len(self.generators) ]
        return next(generator)

    def batch_func(self, param ):
        samples, index_host, ct_samples, ct_index_host = param
 
        bs = self.batch_size
        while True:
            batches = None

            # 必须是可写的 list —— 下面「跳过坏样本」那条路要往 indexes[n_batch] 里换一个替补。
            indexes = list(index_host.multi_get(bs))
            ct_indexes = ct_index_host.multi_get(bs) if ct_samples is not None else None

            t = time.time()
            for n_batch in range(bs):
                # ★ 一张坏图不该让整场训练停下来。以前是 `except: raise Exception(...)` ——
                #   子进程把 traceback 塞队列 → 父进程 raise RuntimeError → train_one_iter 抛
                #   → Train 外层 `except: print; break`。**一张截断的 jpg 就能让几小时的
                #   训练结束**，而且不保存（b37 之前连 save 都不做）。
                #   现在：跳过这张、从 index_host 再取一个替补，batch 大小保持不变
                #  （不能让它变小 —— 那会悄悄改变有效 lr）。连续失败 200 次才认输。
                _tries = 0
                while True:
                    sample_idx = indexes[n_batch]
                    sample = samples[sample_idx]
                    ct_sample = None
                    if ct_samples is not None:
                        ct_sample = ct_samples[ct_indexes[n_batch]]
                    try:
                        x, = SampleProcessor.process ([sample], self.sample_process_options, self.output_sample_types, self.debug, ct_sample=ct_sample)
                        break
                    except Exception as _e:
                        _tries += 1
                        try:
                            _bn = str(getattr(sample, 'filename', '?')).replace(chr(92), '/').split('/')[-1]
                        except Exception:
                            _bn = '?'
                        if _tries <= 5 or _tries % 50 == 0:
                            if isinstance(_e, FileNotFoundError):
                                print("[INFO] Sample %s is no longer in the dataset (deleted?), resampled another one" % _bn, flush=True)
                            else:
                                print("[WARN] 样本 %s 处理失败（第 %d 次）：%s: %s —— 跳过，换一张"
                                      % (_bn, _tries, type(_e).__name__, str(_e)[:120]), flush=True)
                        if _tries >= 200:
                            raise RuntimeError("连续 %d 个样本都处理失败，最后一个是 %s：%s"
                                               % (_tries, _bn, str(_e)[:200]))
                        indexes[n_batch] = index_host.multi_get(1)[0]
                        continue

                if batches is None:
                    batches = [ [] for _ in range(len(x)) ]

                for i in range(len(x)):
                    batches[i].append ( x[i] )

            yield [ np.array(batch) for batch in batches]
