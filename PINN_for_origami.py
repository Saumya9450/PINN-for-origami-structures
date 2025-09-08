import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import xlsxwriter, xlrd
import matplotlib.pylab as plt
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # run the code with the CPU

tf.set_random_seed(1)

def load_target():
    book = xlrd.open_workbook('target1.xlsx')  # The first and second targets are 'target1.xlsx' and 'target2.xlsx', respectively
    sheet =book.sheet_by_name('sheet1')
    m = sheet.nrows
    x, y = np.zeros(m), np.zeros(m)
    for i in range(m):
        x[i] = sheet.cell(i, 0).value
        y[i] = sheet.cell(i, 1).value
    return x, y


def save_data(h, U, filename):
    book = xlsxwriter.Workbook(filename)
    sheet = book.add_worksheet('sheet1')
    for i in range(h.shape[0]):
        sheet.write(i, 0, h[i])
        sheet.write(i, 1, U[i])
    book.close()

def MLP(x, h_number):
    with tf.variable_scope('MLP'):
        l1 = tf.layers.dense(x, 128)
        l1 = tf.nn.sigmoid(l1)
        l2 = tf.layers.dense(l1, 128)
        l2 = tf.nn.sigmoid(l2)
        l3 = tf.layers.dense(l2, h_number)
        output = tf.sin(l3)*np.pi
        output = tf.reshape(output, [h_number])
        output = tf.sort(output, direction='DESCENDING')
        output = tf.reshape(output, [-1, h_number])
    return output

'''If prediction, pre_or_de=0, or if design, pre_or_de=1'''
pre_or_de = 0
if pre_or_de == 0:
    h_lower, h_upper, h_number = 1e-3, 4.5, 1000 # setting the range of height (h_lower, h_upper) and the number of h in this range
    h_list = np.linspace(h_lower, h_upper, h_number).reshape(1, -1)
else:
    h_list, ut = load_target()  # load the target
    h_number = h_list.shape[0]

'''The parameters of the origami structure'''
h = tf.constant(h_list.reshape(1, -1), tf.float64)
delta_alpha = tf.Variable(tf.abs(tf.zeros([1, 1], tf.float64)))
delta_a = tf.Variable(tf.abs(tf.zeros([1, 1], tf.float64)))
n = tf.zeros([1, 1], tf.float64)+6.0  # Setting the side number of the polygon. If prediction, a number will be fed into the constant
r = tf.constant([[1.0]], tf.float64)  # When dimensionless, the outer circle radius of the polygon is reduced, so it is set to 1
c = 2.0*r*tf.sin(np.pi/n)
ka = tf.constant([[1.0]], tf.float64)  # When dimensionless, the stiffness of a side is reduced, so it is set to 1
alpha = tf.nn.sigmoid(delta_alpha)*np.pi  # If prediction, a constant will be fed into the variable of the angle between a and b
a = tf.nn.sigmoid(delta_a)*c/tf.sin(alpha)  # If prediction, a constant will be fed into the variable a
b = c/tf.sin(alpha)*tf.sin(alpha+tf.asin(a*tf.sin(alpha)/c))
kb = a/b*ka
eta = kb/ka
x = tf.concat([h, a, alpha, n], axis=1)  # Connect all parameters
theta = MLP(x, h_number)  # Input all parameters into the MLP, and obtain the rotation angle of the middle polygon.

'''Incorporate physical information'''
ad = tf.sqrt(tf.square(h/2)+4*r**2*tf.sin(theta/2)**2)
bd = tf.sqrt(tf.square(h/2)+4*r**2*tf.sin(theta/2+np.pi/n)**2)
U = n*tf.square(ad-a)+n*eta*tf.square(bd-b)  # It is Eq.(5)
loss_G = tf.reduce_mean(tf.square((1-a/ad)*tf.sin(theta)+eta*(1-b/bd)*tf.sin(theta+2*np.pi/n)))  # It is Eq.(8)
loss_P = tf.reduce_mean(U)  # It is Eq.(11)
optimizer_P = tf.train.AdamOptimizer(2e-3).minimize(loss_P)
if pre_or_de == 1:
    loss_D = tf.reduce_mean(tf.square(U-ut.reshape(1, -1))+loss_G)  # It is Eq.(12)
    optimizer_D = tf.train.AdamOptimizer(1e-2).minimize(loss_D)

'''Training the PINN'''
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    loss_value = [1e6]
    if pre_or_de == 0:
        '''Predicting the potential energy curve'''
        a_f, alpha_f, n_f = np.array([[2.0]]), np.array([[28/180*np.pi]]), np.array([[6.0]])  # Setting the parameters of the origami structure
        for epoch in range(500):
            _, loss_v = sess.run([optimizer_P, loss_P], feed_dict={a: a_f, alpha: alpha_f, n: n_f})
            if loss_v < np.min(loss_value):
                U_P, credibility = sess.run([U, loss_G], feed_dict={a: a_f, alpha: alpha_f, n: n_f})
                loss_value.append(loss_v)
        save_data(h_list.reshape(-1), U_P.reshape(-1), 'Predicted_result.xlsx')
        print('The credibility of the prediction is ', credibility)
        plt.plot(h_list.reshape(-1), U_P.reshape(-1))
        plt.xlabel('h')
        plt.ylabel('U')
        plt.ylim(0.0, 1.0)
        plt.show()

    else:
        '''Designing an origami structure'''
        for epoch in range(10000):
            _, loss_v = sess.run([optimizer_D, loss_D])
            if loss_v < np.min(loss_value):
                a_d, alpha_d, U_P, credibility = sess.run([a, alpha, U, loss_G])
                loss_value.append(loss_v)
                print(epoch, loss_v, credibility)
        print('Designed a and alpha are respectively', a_d[0, 0], 'and', alpha_d[0, 0]/np.pi*180)
        plt.plot(h_list.reshape(-1), U_P.reshape(-1), label='Design')
        plt.plot(h_list.reshape(-1), ut.reshape(-1), 'o', label='Target')
        plt.xlabel('h')
        plt.ylabel('U')
        plt.ylim(0.0, np.max(U_P))
        plt.legend()
        plt.show()
