from flask import Flask, render_template, request
import os
import caption_it

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = '/static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def hello():
    return render_template("index.html")

@app.route('/', methods=['POST'])
def marks():
    if request.method == 'POST':
        # Get the uploaded file
        f = request.files['userfile']
        
        # Save the file to the specified folder
        file_path = os.path.join(UPLOAD_FOLDER, f.filename)
        f.save(file_path)

        # Generate caption for the uploaded image
        caption = caption_it.caption_this_image(file_path)
        
        # Pass image path and caption to the template
        result_dic = {
            'image': file_path,
            'caption': caption
        }

        return render_template("index.html", your_result=result_dic)

if __name__ == '__main__':
    app.run(debug=False, threaded=False)
