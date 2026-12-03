
import { useState } from "react";
import { BlobImg } from "./ui";

export default function Explain({ imageId }) {
  const [open, setOpen] = useState(false);

  return (
    <div style={{ marginTop: 16 }}>
      <button
        className="btn btn-sm btn-line"
        onClick={() => setOpen(!open)}
      >
        {open ? "Hide image analysis" : "Show image analysis"}
      </button>

      {open && (
        <>
          <div className="img-row four">
            <div>
              <p className="muted">Original</p>
              <BlobImg path={`/images/${imageId}/file`} alt="Original" />
            </div>

            <div>
              <p className="muted">Preprocessed</p>
              <BlobImg path={`/images/${imageId}/processed`} alt="Preprocessed" />
            </div>

            <div>
              <p className="muted">Lesion mask</p>
              <BlobImg path={`/images/${imageId}/mask`} alt="Lesion mask" />
            </div>

            <div>
              <p className="muted">Grad-CAM</p>
              <BlobImg path={`/images/${imageId}/gradcam`} alt="Grad-CAM" />
            </div>
          </div>

          <p className="muted">
            Grad-CAM highlights image regions that influenced the AI prediction.
            It does not prove clinical correctness.
          </p>
        </>
      )}
    </div>
  );
}
