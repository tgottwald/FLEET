from typing import Optional

import numba
import numpy as np

# IMPORTANT: Assume ON events have polarity > 0, OFF events < 0

class BaseEventStreamConverter:
    def __init__(self):
        pass

    @property
    def output_shape(self) -> tuple:
        raise NotImplementedError("This method should be implemented by subclasses.")

    @property
    def output_dtype(self) -> np.dtype:
        raise NotImplementedError("This method should be implemented by subclasses.")

    @property
    def output_range(self) -> tuple:
        raise NotImplementedError("This method should be implemented by subclasses.")

    def convert(self, events: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError("This method should be implemented by subclasses.")


class Passthrough(BaseEventStreamConverter):
    def __init__(self, **kwargs):
        super().__init__()

    @property
    def output_shape(self) -> tuple:
        # TODO: Work with max number of events?
        return (-1, 4)  # Variable number of events with 4 values each

    @property
    def output_dtype(self) -> np.dtype:
        return np.float32

    @property
    def output_range(self) -> tuple:
        return (-np.inf, np.inf)

    def convert(self, events: np.ndarray, **kwargs) -> np.ndarray:
        return events


class TemporalSampling(BaseEventStreamConverter):
    def __init__(self, max_length: int = 2048, **kwargs):
        super().__init__()
        self.max_length = max_length
        self.true_event_count = 0

    @property
    def output_shape(self) -> tuple:
        return (self.max_length, 4)  # Fixed number of events with 4 values each

    @property
    def output_dtype(self) -> np.dtype:
        return np.float32

    @property
    def output_range(self) -> tuple:
        return (-np.inf, np.inf)

    def convert(self, events: np.ndarray, t_start: float, **kwargs) -> np.ndarray:
        num_events = events.shape[0]
        self.true_event_count = num_events
        if num_events >= self.max_length:
            # Truncate events if they exceed max_length by taking the most recent ones
            truncated_events = events[-self.max_length :]
            # Substract beginning of sampling period to get relative timestamps
            truncated_events[:, 0] -= t_start
            return truncated_events
        else:
            padded_events = np.zeros((self.max_length, 4), dtype=events.dtype)
            events[:, 0] -= t_start
            padded_events[:num_events] = events
            padded_events[num_events:, 0] = -1.0  # Indicate padding with -1 timestamps
            return padded_events


class StratifiedSampling(BaseEventStreamConverter):
    def __init__(self, max_length: int = 2048, **kwargs):
        super().__init__()
        self.max_length = max_length
        self.true_event_count = 0

    @property
    def output_shape(self) -> tuple:
        return (self.max_length, 4)

    @property
    def output_dtype(self) -> np.dtype:
        return np.float32

    @property
    def output_range(self) -> tuple:
        return (-np.inf, np.inf)

    def convert(
        self, events: np.ndarray, t_start: float, rng: np.random.Generator, **kwargs
    ) -> np.ndarray:
        num_events = events.shape[0]
        self.true_event_count = num_events

        if num_events <= self.max_length:
            padded = np.zeros((self.max_length, 4), dtype=events.dtype)
            events_copy = events.copy()
            events_copy[:, 0] -= t_start
            padded[:num_events] = events_copy
            if num_events < self.max_length:
                padded[num_events:, 0] = -1.0
            return padded

        # Handle Downsampling (Too many events)
        # Stratified approach: Divide num_events into output_size bins

        bin_edges = np.linspace(0, num_events, self.max_length + 1)

        starts = bin_edges[:-1]
        ends = bin_edges[1:]

        # Prevent aliasing by adding random noise
        bin_sizes = ends - starts
        offsets = rng.random(self.max_length) * bin_sizes

        indices = (starts + offsets).astype(np.int32)

        indices = np.clip(indices, 0, num_events - 1)

        sampled_events = events[indices].copy()
        sampled_events[:, 0] -= t_start

        # Random sampling might swap two events near a bin edge -> resort
        sampled_events = sampled_events[np.argsort(sampled_events[:, 0])]

        return sampled_events


# @numba.jit(fastmath=True)
def to_rvt_tensor_jit(events, height, width, num_temporal_bins, dtype=np.int8):
    num_events, data_dim = events.shape
    assert data_dim == 4  # timestamp, x, y, polarity

    # (height, width, num_temporal_bins, num_polarities)
    rvt_tensor = np.zeros(
        (height, width, num_temporal_bins, 2),
        dtype=dtype,
    )

    # Delta_t does not assume sorted timestamps
    t_min = np.min(events[..., 0], axis=-1, keepdims=True)
    t_max = np.max(events[..., 0], axis=-1, keepdims=True)
    delta_t = t_max - t_min + 1e-6  # (batch_size, 1)

    normalized_t = (events[..., 0] - t_min) / delta_t  # (num_events,)
    t_bin = np.floor(normalized_t * num_temporal_bins).astype(np.int32)  # (num_events,)
    t_bin = np.clip(t_bin, 0, num_temporal_bins - 1)

    polarity_idx = (events[..., 3] > 0).astype(np.int32)  # 1 for ON, 0 for OFF
    
    np.add.at(
        rvt_tensor,
        (
            events[..., 2].astype(np.int32),
            events[..., 1].astype(np.int32),
            t_bin,
            polarity_idx,
        ),
        np.abs(events[..., 3]).astype(dtype),
    )


    # Remove "hot pixels" (more than 255 triggered events in a bin (origonal impl: "cutoff_count"))
    rvt_tensor = np.clip(rvt_tensor, 0, np.iinfo(np.uint8).max).astype(np.uint8)

    return rvt_tensor.reshape(
        rvt_tensor.shape[0], rvt_tensor.shape[1], -1
    )  # (height, width, 2 * temporal_bins)


class EventStreamToRVTTensorConverter(BaseEventStreamConverter):
    def __init__(
        self,
        height: int,
        width: int,
        num_temporal_bins: int,
        fast_mode: bool = True,
        **kwargs,
    ):
        # Based on RVT https://arxiv.org/pdf/2212.05598
        # https://github.com/uzh-rpg/RVT/blob/master/data/utils/representations.py#L37
        super().__init__()
        self.sparsity = 0.0
        self.height = height
        self.width = width
        self.num_temporal_bins = num_temporal_bins
        self.fast_mode = fast_mode
        # Set internal dtype used during accumulation
        if fast_mode:
            self.dtype = np.uint8
        else:
            self.dtype = np.uint16

    @property
    def output_shape(self) -> tuple:
        return (self.height, self.width, 2 * self.num_temporal_bins)

    @property
    def output_dtype(self) -> np.dtype:
        return self.dtype

    @property
    def output_range(self) -> tuple:
        return (0, np.iinfo(np.uint8).max)

    def convert(self, events: np.ndarray, **kwargs) -> np.ndarray:
        """
        Convert an event stream to an event tensor representation.

        Args:
            events (np.ndarray): Array of shape (num_events, 4) with columns
                                 [timestamp, x, y, polarity].

        Returns:
            np.ndarray: Event tensor of shape (height, width, 2 * num_temporal_bins).
        """
        if events.shape[0] == 0:
            return np.zeros(
                (self.height, self.width, 2 * self.num_temporal_bins),
                dtype=self.dtype,
            )
        
        event_tensor = to_rvt_tensor_jit(
            events,
            self.height,
            self.width,
            self.num_temporal_bins,
            dtype=self.dtype,
        )

        self.sparsity = np.sum(event_tensor > 0) / event_tensor.size

        return event_tensor


def make_event_stream_converter(
    converter_type: str, **kwargs
) -> BaseEventStreamConverter:
    """Factory function to create event stream converters."""
    if converter_type == "passthrough":
        return Passthrough(**kwargs)
    elif converter_type == "temporal_sampling":
        return TemporalSampling(**kwargs)
    elif converter_type == "stratified_sampling":
        return StratifiedSampling(**kwargs)
    elif converter_type == "rvt_tensor" or converter_type == "rvt":
        return EventStreamToRVTTensorConverter(**kwargs)
    else:
        raise ValueError(f"Unknown converter type: {converter_type}")


def rvt_to_image(rvt, height, width):
    """
    Converts a Recurrent Vision Tensor (RVT) to a visualizable image.
    Assumes RVT is in shape (H, W, C) with values in some range.
    """
    rvt_img = np.array(rvt)
    rvt_img = rvt_img.reshape(
        height,
        width,
        -1,
        2,
    )
    rvt_img = rvt_img.sum(axis=-2)  # Sum over time bins -> shape (H, W, 2)
    # Normalize to [0, 255] for visualization
    rvt_img_min = rvt_img.min()
    rvt_img_max = rvt_img.max()
    if rvt_img_max > rvt_img_min:
        rvt_img = (rvt_img - rvt_img_min) / (rvt_img_max - rvt_img_min) * 255.0

    rvt_img = rvt_img.astype(np.uint8)
    rvt_img[rvt_img > 0] = 255

    return rvt_img


def event_stream_to_image(
    events: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    img = np.zeros((height, width, 2), dtype=np.uint8)
    num_events, data_dim = events.shape
    assert data_dim == 4  # timestamp, x, y, polarity
    # Remove padded timestamps (-1.0)
    valid_events = events[events[:, 0] >= 0.0]
    x = valid_events[:, 1].astype(np.int32)
    y = valid_events[:, 2].astype(np.int32)
    p = np.maximum(0, valid_events[:, 3])  # Map -1.0 -> 0, 1.0 -> 1
    img[y, x, p.astype(np.int32)] = 255
    return img


def event_repr_to_image(
    event_repr: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """
    Converts different event representations to visualizable images.
    Args:
        event_repr (np.ndarray): Event representation array.
        height (int): Height of the original event frame.
        width (int): Width of the original event frame.
    Returns:
        np.ndarray: Visualizable image representation of the events.
    """
    if event_repr.ndim == 3 and event_repr.shape[-1] > 2:
        return rvt_to_image(event_repr, height, width)
    elif event_repr.ndim == 2 and event_repr.shape[-1] == 4:
        return event_stream_to_image(event_repr, height, width)
    else:
        raise ValueError(f"Unknown representation type")
