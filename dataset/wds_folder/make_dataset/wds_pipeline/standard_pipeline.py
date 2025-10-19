import json
import webdataset as wds
import pickle
import torch

from .wds_pipeline_interface import WdsPipelineInterface


class StandardWdsPipeline(WdsPipelineInterface):
    def _get_decode_callbacks(self) -> list:
        callbacks = [
            wds.handle_extension("video.pickle", pickle.loads),
            wds.handle_extension("stats.json", json.loads),
        ]
        return callbacks

    def _get_to_tuple_members(self) -> list:
        members = [
            "video.pickle",
            "stats.json",
            "stats.json",
            "stats.json",
        ]
        return members

    def _get_map_tuple_callbacks(self, decode_video) -> list:
        callbacks = [
            decode_video.video_decoder,
            lambda x: x["label"],  # label
            lambda x: x["category"],  # label text
            lambda x: x["filename"],
        ]
        return callbacks

    def collate_fn(self, batch):
        # ret = {
        #     "video": batch[0].permute(0, 2, 1, 3, 4),
        #     "label": batch[1],
        #     "label_text": batch[2],
        #     "filename": batch[3],
        # }
        video = batch[0].permute(0, 2, 1, 3, 4)
        label = torch.tensor(batch[1]).to(video.device)
        label_text = batch[2]
        file_name = batch[3]
        ret = (video, label, label_text, file_name)
        return ret
