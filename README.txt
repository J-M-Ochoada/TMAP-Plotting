This is a modified script from the original TMAP publication and code.

It allows the upload of structures by csv file, prepares the molecules builds the fingerprints and uses the TMAP and faerun to layout both a static plot in matplot and an interactive plot.

In my case I was only interested in annotating the scafold cluster so the static plot colors by that variable provided in the CSV file.  For the other headers I just used the same dummy value.

The first step is to load conda and create an enviroment using the tmap.yml file.

Then fill in the template with the ID's and smiles for the compounds you would like to plot.  

Then you can execute the python script and it will write the necessary files.

It's a pretty barebones script but does the job and is a good place to start.


